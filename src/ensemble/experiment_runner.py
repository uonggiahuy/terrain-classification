"""Official resumable runner for Confidence-based Adaptive Ensemble experiments.

Executes Stages 0-9 sequentially on full Validation (32,940 patches) using
RTX 4060 GPU for MSR-TerrainCNN EXP06 and CPU for KNN, SVM, and Random Forest,
saving atomic artifacts after each stage without ever accessing Test.

Import-safe: no checkpoints, datasets, or computations run on import.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml

from src.ensemble import (
    CANONICAL_CLASS_NAMES,
    AdaptiveEnsemble,
    analyze_complementarity,
    apply_class_dependent_threshold,
    apply_fixed_threshold,
    build_validation_splits,
    evaluate_ensemble_predictions,
    fit_ensemble_calibrators,
    generate_ensemble_plots,
    generate_prediction_cache,
    load_all_adapters,
    load_calibration_bundle,
    load_prediction_cache,
    optimize_class_dependent_thresholds,
    optimize_weights,
    resolve_device,
    run_ens01_to_ens04,
    run_loso_calibration_diagnostic,
    save_calibration_bundle,
    slice_prediction_cache,
    stable_softmax,
    sweep_fixed_thresholds,
    weighted_soft_voting,
)
from src.evaluation.benchmark_ensemble import benchmark_multiple_configs
from src.models.cnn_utils import compute_classification_metrics, save_json_atomic, seed_everything


def _audit_environment(project_root: Path, ds_cfg: Mapping[str, Any], ens_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Collect hardware, memory, disk, package, manifest, features.npz, and checkpoint checks."""
    meminfo: dict[str, str] = {}
    mem_path = Path("/proc/meminfo")
    if mem_path.is_file():
        for line in mem_path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meminfo[k.strip()] = v.strip()

    total_disk, _, free_disk = shutil.disk_usage(project_root)
    pkgs = ("numpy", "pandas", "Pillow", "scikit-learn", "torch", "torchvision", "joblib", "scipy", "PyYAML")
    pkg_versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            pkg_versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    gpu_info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        free_vram, total_vram = torch.cuda.mem_get_info(0)
        gpu_info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_free_gb": round(free_vram / 1e9, 3),
            "vram_total_gb": round(total_vram / 1e9, 3),
        })

    ckpt_checks: dict[str, Any] = {}
    for cname, cinfo in ens_cfg["components"].items():
        ckpt_p = project_root / cinfo["checkpoint_path"]
        meta_p = (project_root / cinfo["metadata_path"]) if cinfo.get("metadata_path") else None
        ckpt_checks[cname] = {
            "checkpoint_path": cinfo["checkpoint_path"],
            "checkpoint_exists": ckpt_p.is_file(),
            "checkpoint_size_mb": round(ckpt_p.stat().st_size / (1024 * 1024), 2) if ckpt_p.is_file() else 0.0,
            "metadata_path": cinfo.get("metadata_path"),
            "metadata_exists": bool(meta_p is not None and meta_p.is_file()),
        }

    manifest_path = project_root / ds_cfg["paths"]["manifest"]
    features_path = project_root / ds_cfg["paths"]["traditional_ml_features_npz"]
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_cores": int(os.cpu_count() or 1),
        "ram_total": meminfo.get("MemTotal"),
        "ram_available": meminfo.get("MemAvailable"),
        "disk_free_gb": round(free_disk / 1e9, 2),
        "disk_total_gb": round(total_disk / 1e9, 2),
        "gpu": gpu_info,
        "package_versions": pkg_versions,
        "manifest_path": ds_cfg["paths"]["manifest"],
        "manifest_exists": manifest_path.is_file(),
        "features_npz_path": ds_cfg["paths"]["traditional_ml_features_npz"],
        "features_npz_exists": features_path.is_file(),
        "class_mapping": dict(ds_cfg["class_mapping"]),
        "checkpoints": ckpt_checks,
    }


def _extract_summary_row(name: str, m: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one method metric dictionary into a clean CSV comparison row."""
    hs = m.get("hard_surface_metrics") or {}
    crit = m.get("critical_error_counts") or {}
    ad = m.get("adaptive") or {}
    row: dict[str, Any] = {
        "method": name,
        "n_samples": int(ad.get("n_samples", sum(v["support"] for v in m["per_class"].values()))),
        "accuracy": float(m["accuracy"]),
        "macro_f1": float(m["macro_f1"]),
        "balanced_accuracy": float(m["balanced_accuracy"]),
        "weighted_f1": float(m["weighted_f1"]),
        "macro_precision": float(m["macro_precision"]),
        "macro_recall": float(m["macro_recall"]),
        "hs_precision": float(hs.get("precision", 0.0)),
        "hs_recall": float(hs.get("recall", 0.0)),
        "hs_f1": float(hs.get("f1", 0.0)),
        "hs_fpr": float(hs.get("fpr", 0.0)),
        "hs_fnr": float(hs.get("fnr", 0.0)),
        "hs_patch_iou": float(hs.get("patch_level_iou", 0.0)),
        "gravel_to_hard_surface": int(crit.get("gravel_to_hard_surface", 0)),
        "grass_to_hard_surface": int(crit.get("grass_to_hard_surface", 0)),
        "mulch_to_hard_surface": int(crit.get("mulch_to_hard_surface", 0)),
        "hard_surface_to_gravel": int(crit.get("hard_surface_to_gravel", 0)),
        "gravel_to_mulch": int(crit.get("gravel_to_mulch", 0)),
        "early_exit_rate": float(ad.get("early_exit_rate", 0.0)),
        "fallback_rate": float(ad.get("fallback_rate", 0.0)),
        "average_active_models": float(ad.get("average_active_models", 1.0)),
        "cnn_errors_fixed": int(ad.get("cnn_errors_fixed", 0)),
        "cnn_correct_broken": int(ad.get("cnn_correct_broken", 0)),
        "net_error_reduction": int(ad.get("net_error_reduction", 0)),
    }
    for cls_name in CANONICAL_CLASS_NAMES:
        row[f"{cls_name}_f1"] = float(m["per_class"][cls_name]["f1"])
        row[f"{cls_name}_precision"] = float(m["per_class"][cls_name]["precision"])
        row[f"{cls_name}_recall"] = float(m["per_class"][cls_name]["recall"])
    return row


def _evaluate_split_suite(
    y_true: np.ndarray,
    cal_probs: Mapping[str, np.ndarray],
    uncal_probs: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    fixed_ops: Mapping[str, Mapping[str, Any]],
    class_ops: Mapping[str, Mapping[str, Any]],
    no_knn_weights: Mapping[str, float] | None = None,
    no_knn_tau: float | None = None,
) -> dict[str, Any]:
    """Evaluate 4 base models + ENS01 + ENS02 (3 ops) + ENS03 (3 ops) + ENS04 ablations."""
    n = len(y_true)
    sec_cnt = sum(1 for k in ("knn", "svm", "rf") if float(weights.get(k, 0.0)) > 0.0)
    results: dict[str, Any] = {}

    # 4 base models (standalone raw checkpoint outputs -> average_active_models = 1.0)
    for mname in ("knn", "svm", "rf", "cnn"):
        ee = np.ones((n,), dtype=bool) if mname == "cnn" else np.zeros((n,), dtype=bool)
        results[f"base_{mname}"] = evaluate_ensemble_predictions(
            y_true,
            uncal_probs[mname],
            cal_probs["cnn"],
            ee,
            class_names=CANONICAL_CLASS_NAMES,
            active_secondary_count=0,
            is_standalone=True,
        )

    fused_cal = weighted_soft_voting(cal_probs, weights, num_classes=len(CANONICAL_CLASS_NAMES))
    results["ENS01_full_weighted_soft_voting"] = evaluate_ensemble_predictions(
        y_true,
        fused_cal,
        cal_probs["cnn"],
        np.zeros((n,), dtype=bool),
        class_names=CANONICAL_CLASS_NAMES,
        active_secondary_count=sec_cnt,
    )

    for op_name in ("accuracy_oriented", "balanced", "efficiency_oriented"):
        op_f = fixed_ops.get(op_name)
        if op_f is not None:
            tau = float(op_f["threshold"])
            p_f, ee_f = apply_fixed_threshold(cal_probs["cnn"], fused_cal, tau)
            res_f = evaluate_ensemble_predictions(
                y_true, p_f, cal_probs["cnn"], ee_f, class_names=CANONICAL_CLASS_NAMES, active_secondary_count=sec_cnt
            )
            res_f["config_params"] = {"threshold": tau, "weights": dict(weights)}
            results[f"ENS02_fixed_{op_name}"] = res_f

        op_c = class_ops.get(op_name)
        if op_c is not None:
            cthr = dict(op_c["thresholds"])
            p_c, ee_c = apply_class_dependent_threshold(cal_probs["cnn"], fused_cal, cthr, CANONICAL_CLASS_NAMES)
            res_c = evaluate_ensemble_predictions(
                y_true, p_c, cal_probs["cnn"], ee_c, class_names=CANONICAL_CLASS_NAMES, active_secondary_count=sec_cnt
            )
            res_c["config_params"] = {"class_thresholds": cthr, "weights": dict(weights)}
            results[f"ENS03_class_{op_name}"] = res_c

    # ENS04 uncalibrated ablations (same weights & balanced thresholds)
    fused_uncal = weighted_soft_voting(uncal_probs, weights, num_classes=len(CANONICAL_CLASS_NAMES))
    if fixed_ops.get("balanced") is not None:
        tau_b = float(fixed_ops["balanced"]["threshold"])
        p_u_f, ee_u_f = apply_fixed_threshold(uncal_probs["cnn"], fused_uncal, tau_b)
        res_u_f = evaluate_ensemble_predictions(
            y_true, p_u_f, uncal_probs["cnn"], ee_u_f, class_names=CANONICAL_CLASS_NAMES, active_secondary_count=sec_cnt
        )
        res_u_f["config_params"] = {
            "threshold": tau_b,
            "weights": dict(weights),
            "calibration_removed": "CNN temperature=1.0, SVM raw softmax(margins), RF/KNN native probs",
        }
        results["ENS04_fixed_balanced_no_calibration"] = res_u_f

    if class_ops.get("balanced") is not None:
        cthr_b = dict(class_ops["balanced"]["thresholds"])
        p_u_c, ee_u_c = apply_class_dependent_threshold(uncal_probs["cnn"], fused_uncal, cthr_b, CANONICAL_CLASS_NAMES)
        res_u_c = evaluate_ensemble_predictions(
            y_true, p_u_c, uncal_probs["cnn"], ee_u_c, class_names=CANONICAL_CLASS_NAMES, active_secondary_count=sec_cnt
        )
        res_u_c["config_params"] = {
            "class_thresholds": cthr_b,
            "weights": dict(weights),
            "calibration_removed": "CNN temperature=1.0, SVM raw softmax(margins), RF/KNN native probs",
        }
        results["ENS04_class_balanced_no_calibration"] = res_u_c

    if no_knn_weights is not None and no_knn_tau is not None:
        nk_cnt = sum(1 for k in ("svm", "rf") if float(no_knn_weights.get(k, 0.0)) > 0.0)
        fused_nk = weighted_soft_voting(cal_probs, no_knn_weights, num_classes=len(CANONICAL_CLASS_NAMES))
        p_nk, ee_nk = apply_fixed_threshold(cal_probs["cnn"], fused_nk, float(no_knn_tau))
        res_nk = evaluate_ensemble_predictions(
            y_true, p_nk, cal_probs["cnn"], ee_nk, class_names=CANONICAL_CLASS_NAMES, active_secondary_count=nk_cnt
        )
        res_nk["config_params"] = {"threshold": float(no_knn_tau), "weights": dict(no_knn_weights), "reduced_no_knn": True}
        results["ENS_pruned_no_knn_fixed"] = res_nk

    return results


def _sample_stratified_patches(
    cache: Mapping[str, Any],
    subset_indices: Sequence[int],
    n_samples: int,
    dataset_root: Path,
    seed: int = 42,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Deterministically sample `n_samples` class-stratified patches from `subset_indices`."""
    idx_arr = np.asarray(subset_indices, dtype=np.int64)
    y_sub = np.asarray(cache["y_true"], dtype=np.int64)[idx_arr]
    rng = np.random.default_rng(seed)

    chosen: list[int] = []
    for c in range(len(CANONICAL_CLASS_NAMES)):
        c_rows = idx_arr[y_sub == c]
        if len(c_rows) == 0:
            continue
        quota = max(1, int(round(n_samples * (len(c_rows) / len(idx_arr)))))
        take = min(quota, len(c_rows))
        picked = rng.choice(c_rows, size=take, replace=False).tolist()
        chosen.extend(picked)

    chosen_set = set(chosen)
    if len(chosen) < min(n_samples, len(idx_arr)):
        remaining = [int(i) for i in idx_arr if int(i) not in chosen_set]
        extra = rng.choice(remaining, size=min(n_samples - len(chosen), len(remaining)), replace=False).tolist()
        chosen.extend(extra)
    chosen = chosen[:n_samples]
    rng.shuffle(chosen)

    patches: list[np.ndarray] = []
    paths = np.asarray(cache["patch_path"], dtype=str)
    for row_i in chosen:
        with Image.open(dataset_root / str(paths[row_i])) as img:
            patches.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
    return patches, np.asarray(chosen, dtype=np.int64)


def run_official_experiment(run_id: str = "adaptive_ens_rugd_hs_v1", project_root: str | Path = ".") -> dict[str, Any]:
    """Run all official Adaptive Ensemble optimization & evaluation stages on Validation."""
    t_total0 = time.perf_counter()
    stage_timings: dict[str, float] = {}
    root = Path(project_root).resolve()

    with (root / "configs/dataset.yaml").open(encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with (root / "configs/ensemble.yaml").open(encoding="utf-8") as f:
        ens_cfg = yaml.safe_load(f)

    seed = int(ds_cfg["seed"])
    seed_everything(seed)
    device = resolve_device("auto")

    metrics_dir = root / ens_cfg["metrics_dir"] / run_id
    figures_dir = root / ens_cfg["figures_dir"] / f"ensemble_{run_id}"
    cache_dir = root / ens_cfg["predictions_dir"] / f"ensemble_{run_id}"
    ckpt_dir = root / ens_cfg["checkpoint_dir"] / run_id
    for d in (metrics_dir, figures_dir, cache_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 0: Environment Audit
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    env_audit = _audit_environment(root, ds_cfg, ens_cfg)
    save_json_atomic(metrics_dir / "environment_audit.json", env_audit)
    stage_timings["stage0_env_audit_s"] = round(time.perf_counter() - t0, 3)
    print(f"[Stage 0] GPU={env_audit['gpu'].get('gpu_name')} | RAM avail={env_audit['ram_available']} | Disk free={env_audit['disk_free_gb']}GB")

    # ------------------------------------------------------------------
    # Stage 1: Full Validation Prediction Cache (32,940 samples)
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    adapters = load_all_adapters(
        components_config=ens_cfg["components"],
        project_root=root,
        device=device,
        target_classes=CANONICAL_CLASS_NAMES,
    )
    dataset_root = root / ds_cfg["paths"]["dataset_root"]
    manifest_path = root / ds_cfg["paths"]["manifest"]
    features_npz_path = root / ds_cfg["paths"]["traditional_ml_features_npz"]
    cache_npz_path = cache_dir / "val_predictions_cache.npz"

    manifest_df = pd.read_csv(manifest_path, keep_default_na=False)
    expected_val_df = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)

    cache_reused = False
    if cache_npz_path.is_file():
        loaded_cache = load_prediction_cache(cache_npz_path)
        if np.array_equal(np.asarray(loaded_cache["patch_path"], dtype=str), expected_val_df["patch_path"].to_numpy(dtype=str)):
            cache = loaded_cache
            cache_reused = True
            print(f"[Stage 1] Reused verified val cache: {cache_npz_path} (N={len(cache['y_true'])})")

    if not cache_reused:
        cache = generate_prediction_cache(
            adapters=adapters,
            manifest_path=manifest_path,
            dataset_root=dataset_root,
            output_path=cache_npz_path,
            split="val",
            features_npz_path=features_npz_path,
            use_precomputed_features=True,
            verify_feature_samples=10,
            batch_size=256,
            max_samples=None,
            seed=seed,
        )
        print(f"[Stage 1] Generated full val cache: {cache_npz_path} (N={len(cache['y_true'])})")

    # Also compute SVM pipeline.predict() directly to compare vs softmax(decision_function)
    val_mask = (manifest_df["split"] == "val").to_numpy()
    with np.load(features_npz_path, allow_pickle=True) as npz:
        X_val = np.asarray(npz["X"][val_mask], dtype=np.float32)
    svm_raw_pred = adapters["svm"].predict_raw_from_features(X_val, chunk_size=4096)
    stage_timings["stage1_prediction_cache_s"] = round(time.perf_counter() - t1, 3)

    # ------------------------------------------------------------------
    # Stage 2: Base Model Reproduction Check on Full Validation (32,940)
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    y_val = np.asarray(cache["y_true"], dtype=np.int64)
    base_full_val = {
        "cnn_exp06": compute_classification_metrics(y_val, np.argmax(cache["cnn_probs"], axis=1), CANONICAL_CLASS_NAMES),
        "knn": compute_classification_metrics(y_val, np.argmax(cache["knn_probs"], axis=1), CANONICAL_CLASS_NAMES),
        "svm_raw_predict": compute_classification_metrics(y_val, svm_raw_pred, CANONICAL_CLASS_NAMES),
        "svm_margin_argmax": compute_classification_metrics(y_val, np.argmax(cache["svm_probs_uncalibrated"], axis=1), CANONICAL_CLASS_NAMES),
        "random_forest": compute_classification_metrics(y_val, np.argmax(cache["rf_probs"], axis=1), CANONICAL_CLASS_NAMES),
    }
    cnn_m = base_full_val["cnn_exp06"]
    print(
        f"[Stage 2] CNN EXP06 Full Val: Acc={cnn_m['accuracy']*100:.4f}% | MacroF1={cnn_m['macro_f1']*100:.4f}% | "
        f"HS_P={cnn_m['hard_surface_metrics']['precision']*100:.4f}% | HS_R={cnn_m['hard_surface_metrics']['recall']*100:.4f}% | "
        f"Gravel->HS={cnn_m['critical_error_counts']['gravel_to_hard_surface']}"
    )
    if abs(cnn_m["accuracy"] - 0.939375) > 5e-4 or abs(cnn_m["macro_f1"] - 0.903032) > 5e-4:
        raise RuntimeError(
            f"CNN EXP06 full validation reproduction mismatch! Got Acc={cnn_m['accuracy']:.6f}, MacroF1={cnn_m['macro_f1']:.6f}"
        )
    svm_margin_match = float(np.mean(svm_raw_pred == np.argmax(cache["svm_probs_uncalibrated"], axis=1)))
    base_full_val["svm_raw_vs_margin_argmax_agreement"] = svm_margin_match
    save_json_atomic(metrics_dir / "base_model_reproduction_full_val.json", base_full_val)

    base_rows = []
    for k, m in base_full_val.items():
        if isinstance(m, Mapping) and "accuracy" in m:
            row = _extract_summary_row(k, m)
            base_rows.append(row)
    pd.DataFrame(base_rows).to_csv(metrics_dir / "base_model_comparison.csv", index=False)
    stage_timings["stage2_base_reproduction_s"] = round(time.perf_counter() - t2, 3)

    # ------------------------------------------------------------------
    # Stage 3: Model Complementarity Analysis (Full Val & Held-out Eval later)
    # ------------------------------------------------------------------
    t3 = time.perf_counter()
    comp_full = analyze_complementarity(
        y_val,
        cache["cnn_probs"],
        cache["knn_probs"],
        cache["svm_probs_uncalibrated"],
        cache["rf_probs"],
        class_names=CANONICAL_CLASS_NAMES,
    )
    stage_timings["stage3_complementarity_s"] = round(time.perf_counter() - t3, 3)

    # ------------------------------------------------------------------
    # Stage 4: Validation Sub-splits (20-block 30/40/30) & Probability Calibration
    # ------------------------------------------------------------------
    t4 = time.perf_counter()
    ratios_cfg = ens_cfg["adaptive"]["validation_split_strategy"]["ratios"]
    val_splits = build_validation_splits(
        cache,
        ratios=(ratios_cfg["calibration"], ratios_cfg["tuning"], ratios_cfg["eval"]),
        class_names=CANONICAL_CLASS_NAMES,
        save_path=metrics_dir / "validation_subsplits.json",
    )
    cal_idx = np.asarray(val_splits["indices"]["calibration"], dtype=np.int64)
    tune_idx = np.asarray(val_splits["indices"]["tuning"], dtype=np.int64)
    eval_idx = np.asarray(val_splits["indices"]["eval"], dtype=np.int64)

    cache_cal = slice_prediction_cache(cache, cal_idx)
    cache_tune = slice_prediction_cache(cache, tune_idx)
    cache_eval = slice_prediction_cache(cache, eval_idx)

    calibrators, cal_summary = fit_ensemble_calibrators(
        cache_cal=cache_cal,
        cache_select=cache_tune,
        cache_eval=cache_eval,
        class_names=CANONICAL_CLASS_NAMES,
        seed=seed,
    )
    loso_cal = run_loso_calibration_diagnostic(cache, val_splits, class_names=CANONICAL_CLASS_NAMES, seed=seed)
    cal_full_report = {
        **cal_summary,
        "loso_diagnostic": loso_cal,
    }
    save_calibration_bundle(calibrators, cal_full_report, cache_dir / "fitted_calibration")
    save_json_atomic(metrics_dir / "calibration_metrics.json", cal_full_report)

    def _build_prob_views(sub_cache: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        cal_p = {
            "cnn": calibrators["cnn"].predict_proba(sub_cache["cnn_logits"]),
            "svm": calibrators["svm"].predict_proba(sub_cache["svm_margins"]),
            "rf": calibrators["rf"].predict_proba(sub_cache["rf_probs"]),
            "knn": calibrators["knn"].predict_proba(sub_cache["knn_probs"]),
        }
        uncal_p = {
            "cnn": np.asarray(sub_cache["cnn_probs"], dtype=np.float64),
            "svm": np.asarray(sub_cache["svm_probs_uncalibrated"], dtype=np.float64),
            "rf": np.asarray(sub_cache["rf_probs"], dtype=np.float64),
            "knn": np.asarray(sub_cache["knn_probs"], dtype=np.float64),
        }
        return cal_p, uncal_p

    cal_tune, uncal_tune = _build_prob_views(cache_tune)
    cal_eval, uncal_eval = _build_prob_views(cache_eval)
    cal_all, uncal_all = _build_prob_views(cache)

    comp_full_cal = analyze_complementarity(
        y_val, cal_all["cnn"], cal_all["knn"], cal_all["svm"], cal_all["rf"], CANONICAL_CLASS_NAMES
    )
    comp_eval_raw = analyze_complementarity(
        cache_eval["y_true"], uncal_eval["cnn"], uncal_eval["knn"], uncal_eval["svm"], uncal_eval["rf"], CANONICAL_CLASS_NAMES
    )
    comp_eval_cal = analyze_complementarity(
        cache_eval["y_true"], cal_eval["cnn"], cal_eval["knn"], cal_eval["svm"], cal_eval["rf"], CANONICAL_CLASS_NAMES
    )
    save_json_atomic(
        metrics_dir / "model_complementarity.json",
        {
            "methodology_note": (
                "Raw uncalibrated complementarity uses original checkpoint argmax/softmax(decision_function); "
                "calibrated complementarity uses fitted post-hoc calibrators (KNN/RF ovr_isotonic, SVM "
                "multinomial_logistic, CNN Temperature Scaling), which can shift argmax slightly on KNN/SVM/RF."
            ),
            "full_validation": comp_full,
            "full_validation_raw_uncalibrated": comp_full,
            "full_validation_calibrated": comp_full_cal,
            "held_out_eval_subset": comp_eval_raw,
            "held_out_eval_raw_uncalibrated": comp_eval_raw,
            "held_out_eval_calibrated": comp_eval_cal,
        },
    )
    stage_timings["stage4_splits_calibration_s"] = round(time.perf_counter() - t4, 3)

    print(
        f"[Stage 4] CNN T={calibrators['cnn'].temperature:.4f} | "
        f"SVM={cal_summary['svm']['selected_method']} | "
        f"RF={cal_summary['rf']['selected_method']} | "
        f"KNN={cal_summary['knn']['selected_method']}"
    )

    # ------------------------------------------------------------------
    # Stage 5: Weight Optimization on Tuning Subset (13,224 samples)
    # ------------------------------------------------------------------
    t5 = time.perf_counter()
    w_cfg = ens_cfg["adaptive"]["weight_optimization"]
    weight_opt = optimize_weights(
        probs_by_model=cal_tune,
        y_true=cache_tune["y_true"],
        step=w_cfg["simplex_step"],
        refine_step=w_cfg["local_refine_step"],
        refine_top_k=w_cfg["refine_top_k"],
        hs_precision_f1_tolerance=w_cfg["hs_precision_f1_tolerance"],
    )
    weight_df_rows = [
        {
            **{f"w_{m}": r["weights"][m] for m in ("cnn", "knn", "svm", "rf")},
            "active_models": "+".join(r["active_models"]),
            "macro_f1": r["macro_f1"],
            "accuracy": r["accuracy"],
            "balanced_accuracy": r["balanced_accuracy"],
            "hard_surface_precision": r["hard_surface_precision"],
            "hard_surface_recall": r["hard_surface_recall"],
            "hard_surface_f1": r["hard_surface_f1"],
            "hard_surface_iou": r["hard_surface_iou"],
            "gravel_to_hard_surface": r["gravel_to_hard_surface"],
            "total_false_hard_surface": r["total_false_hard_surface"],
        }
        for r in weight_opt["all_candidates"]
    ]
    pd.DataFrame(weight_df_rows).to_csv(metrics_dir / "weight_search_results.csv", index=False)
    compact_weights = {k: v for k, v in weight_opt.items() if k != "all_candidates"}
    save_json_atomic(metrics_dir / "fusion_weights.json", compact_weights)

    best_weights = weight_opt["best_macro_f1"]["weights"]
    no_knn_best = weight_opt["zero_weight_ablations"]["without_knn"]
    no_knn_weights = no_knn_best["weights"] if float(best_weights.get("knn", 0.0)) > 0.0 else None
    stage_timings["stage5_weight_opt_s"] = round(time.perf_counter() - t5, 3)
    print(f"[Stage 5] Optimal weights (tuning): {best_weights} | tune Macro-F1={weight_opt['best_macro_f1']['macro_f1']*100:.4f}%")

    # ------------------------------------------------------------------
    # Stage 6: Confidence Threshold Optimization on Tuning Subset
    # ------------------------------------------------------------------
    t6 = time.perf_counter()
    fused_tune = weighted_soft_voting(cal_tune, best_weights, num_classes=len(CANONICAL_CLASS_NAMES))
    sec_cnt = sum(1 for k in ("knn", "svm", "rf") if float(best_weights.get(k, 0.0)) > 0.0)

    fixed_sweep = sweep_fixed_thresholds(
        cnn_probs=cal_tune["cnn"],
        fused_probs=fused_tune,
        y_true=cache_tune["y_true"],
        active_secondary_count=sec_cnt,
        class_names=CANONICAL_CLASS_NAMES,
    )
    fixed_rows = [fixed_sweep["always_early_exit"], *fixed_sweep["sweep"], fixed_sweep["always_fallback"]]
    pd.DataFrame(fixed_rows).to_csv(metrics_dir / "fixed_threshold_results.csv", index=False)

    bal_fixed_tau = float(
        (fixed_sweep["operating_points"]["balanced"] or fixed_sweep["operating_points"]["accuracy_oriented"])["threshold"]
    )
    class_opt = optimize_class_dependent_thresholds(
        cnn_probs=cal_tune["cnn"],
        fused_probs=fused_tune,
        y_true=cache_tune["y_true"],
        init_thresholds=ens_cfg["adaptive"]["threshold_optimization"]["class_dependent_init"],
        active_secondary_count=sec_cnt,
        class_names=CANONICAL_CLASS_NAMES,
        seed_fixed_threshold=bal_fixed_tau,
    )
    class_rows = [
        {
            **{f"tau_{c}": r["thresholds"][c] for c in CANONICAL_CLASS_NAMES},
            "macro_f1": r["macro_f1"],
            "accuracy": r["accuracy"],
            "balanced_accuracy": r["balanced_accuracy"],
            "hard_surface_precision": r["hard_surface_precision"],
            "hard_surface_recall": r["hard_surface_recall"],
            "hard_surface_f1": r["hard_surface_f1"],
            "hard_surface_iou": r["hard_surface_iou"],
            "gravel_to_hard_surface": r["gravel_to_hard_surface"],
            "early_exit_rate": r["early_exit_rate"],
            "fallback_rate": r["fallback_rate"],
            "average_active_models": r["average_active_models"],
            "estimated_relative_compute_cost": r["estimated_relative_compute_cost"],
        }
        for r in class_opt["top_10_by_macro_f1"]
    ]
    pd.DataFrame(class_rows).to_csv(metrics_dir / "class_threshold_results.csv", index=False)

    pareto_rows = [
        {"mode": "ENS02_fixed", **{k: v for k, v in r.items() if k != "label"}} for r in fixed_sweep["pareto_frontier"]
    ] + [
        {"mode": "ENS03_class_dependent", **{f"tau_{c}": r["thresholds"][c] for c in CANONICAL_CLASS_NAMES}, **{k: v for k, v in r.items() if k != "thresholds"}}
        for r in class_opt["pareto_frontier"]
    ]
    pd.DataFrame(pareto_rows).to_csv(metrics_dir / "pareto_frontier.csv", index=False)

    operating_points_doc = {
        "weights_used": best_weights,
        "ENS02_fixed": fixed_sweep["operating_points"],
        "ENS03_class_dependent": class_opt["operating_points"],
        "hard_surface_threshold_sensitivity": class_opt["hard_surface_sensitivity"],
    }
    if no_knn_weights is not None:
        fused_nk_tune = weighted_soft_voting(cal_tune, no_knn_weights, num_classes=len(CANONICAL_CLASS_NAMES))
        nk_cnt = sum(1 for k in ("svm", "rf") if float(no_knn_weights.get(k, 0.0)) > 0.0)
        nk_sweep = sweep_fixed_thresholds(cal_tune["cnn"], fused_nk_tune, cache_tune["y_true"], active_secondary_count=nk_cnt)
        operating_points_doc["ENS_pruned_no_knn"] = {
            "weights": no_knn_weights,
            "operating_points": nk_sweep["operating_points"],
        }
        no_knn_tau = float((nk_sweep["operating_points"]["balanced"] or nk_sweep["operating_points"]["accuracy_oriented"])["threshold"])
    else:
        no_knn_tau = None

    save_json_atomic(metrics_dir / "operating_points.json", operating_points_doc)
    save_json_atomic(
        metrics_dir / "confidence_thresholds.json",
        {
            "fixed_always_early_exit": fixed_sweep["always_early_exit"],
            "fixed_always_fallback": fixed_sweep["always_fallback"],
            "fixed_operating_points": fixed_sweep["operating_points"],
            "class_dependent_operating_points": class_opt["operating_points"],
            "hard_surface_threshold_sensitivity": class_opt["hard_surface_sensitivity"],
        },
    )
    stage_timings["stage6_threshold_opt_s"] = round(time.perf_counter() - t6, 3)

    # ------------------------------------------------------------------
    # Stage 7: Controlled Comparison (Held-out Eval, Tuning, and Full-Val Descriptive)
    # ------------------------------------------------------------------
    t7 = time.perf_counter()
    fixed_ops = fixed_sweep["operating_points"]
    class_ops = class_opt["operating_points"]

    eval_suite = _evaluate_split_suite(
        cache_eval["y_true"], cal_eval, uncal_eval, best_weights, fixed_ops, class_ops, no_knn_weights, no_knn_tau
    )
    tune_suite = _evaluate_split_suite(
        cache_tune["y_true"], cal_tune, uncal_tune, best_weights, fixed_ops, class_ops, no_knn_weights, no_knn_tau
    )
    full_suite = _evaluate_split_suite(
        y_val, cal_all, uncal_all, best_weights, fixed_ops, class_ops, no_knn_weights, no_knn_tau
    )

    # Boundary-buffer check on held_out_eval excluding frames directly on block boundaries
    eval_fids = np.array([f"{cache_eval['sequence'][i]}::{cache_eval['frame'][i]}" for i in range(len(cache_eval["y_true"]))])
    non_boundary_mask = ~np.isin(eval_fids, np.array(val_splits["boundary_frame_ids"], dtype=str))
    eval_interior_suite = None
    if int(np.sum(non_boundary_mask)) > 100:
        eval_interior_suite = _evaluate_split_suite(
            cache_eval["y_true"][non_boundary_mask],
            {k: v[non_boundary_mask] for k, v in cal_eval.items()},
            {k: v[non_boundary_mask] for k, v in uncal_eval.items()},
            best_weights,
            fixed_ops,
            class_ops,
            no_knn_weights,
            no_knn_tau,
        )

    pd.DataFrame([_extract_summary_row(k, v) for k, v in eval_suite.items()]).to_csv(
        metrics_dir / "ensemble_comparison.csv", index=False
    )
    pd.DataFrame([_extract_summary_row(k, v) for k, v in tune_suite.items()]).to_csv(
        metrics_dir / "ensemble_comparison_tuning.csv", index=False
    )
    pd.DataFrame([_extract_summary_row(k, v) for k, v in full_suite.items()]).to_csv(
        metrics_dir / "ensemble_comparison_full_val_descriptive.csv", index=False
    )

    # Save classification reports & confusion matrices per method
    reports_dir = metrics_dir / "classification_reports"
    cm_dir = metrics_dir / "confusion_matrices"
    reports_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)
    for mname, mres in eval_suite.items():
        save_json_atomic(reports_dir / f"{mname}_held_out_eval.json", mres["classification_report"])
        cm_df = pd.DataFrame(
            mres["confusion_matrix"],
            index=[f"true_{c}" for c in CANONICAL_CLASS_NAMES],
            columns=[f"pred_{c}" for c in CANONICAL_CLASS_NAMES],
        )
        cm_df.to_csv(cm_dir / f"{mname}_held_out_eval.csv")

    save_json_atomic(
        metrics_dir / "evaluation_suites_all.json",
        {
            "held_out_eval": eval_suite,
            "held_out_eval_interior_no_boundary": eval_interior_suite,
            "tuning": tune_suite,
            "full_val_descriptive_only": full_suite,
        },
    )
    stage_timings["stage7_comparison_s"] = round(time.perf_counter() - t7, 3)

    # ------------------------------------------------------------------
    # Stage 8 & 9a: Construct & Save Candidate Configurations + Live Benchmark
    # ------------------------------------------------------------------
    t8 = time.perf_counter()
    for k, cal_obj in calibrators.items():
        adapters[k].set_calibrator(cal_obj)

    def _build_candidate(gating_mode: str, w: Mapping[str, float], tau: float, cthr: Mapping[str, float]) -> AdaptiveEnsemble:
        return AdaptiveEnsemble(
            cnn_adapter=adapters["cnn"],
            secondary_adapters={"knn": adapters["knn"], "svm": adapters["svm"], "rf": adapters["rf"]},
            feature_extractor=adapters["feature_extractor"],
            weights=w,
            gating_mode=gating_mode,
            global_threshold=tau,
            class_thresholds=cthr,
            use_calibration=True,
            skip_zero_weight_models=w_cfg["skip_zero_weight_models_in_deployment"],
            metadata={
                "official_experiment_run_id": run_id,
                "status": "candidate_not_locked_for_test",
                "dataset_version": ds_cfg["dataset_version"],
                "split_identifier": ds_cfg["split"]["canonical_identifier"],
                "validation_split_strategy": val_splits["strategy"],
            },
        )

    default_cthr = ens_cfg["adaptive"]["threshold_optimization"]["class_dependent_init"]
    cand_ensembles: dict[str, AdaptiveEnsemble] = {}
    cand_ensembles["ENS01_full_weighted_soft_voting"] = _build_candidate("always_fallback", best_weights, 1.01, default_cthr)

    for op_name in ("accuracy_oriented", "balanced", "efficiency_oriented"):
        if fixed_ops.get(op_name) is not None:
            cand_ensembles[f"ENS02_fixed_{op_name}"] = _build_candidate(
                "fixed", best_weights, float(fixed_ops[op_name]["threshold"]), default_cthr
            )
        if class_ops.get(op_name) is not None:
            cand_ensembles[f"ENS03_class_{op_name}"] = _build_candidate(
                "class_dependent", best_weights, bal_fixed_tau, class_ops[op_name]["thresholds"]
            )
    if no_knn_weights is not None and no_knn_tau is not None:
        cand_ensembles["ENS_pruned_no_knn_fixed"] = _build_candidate(
            "fixed", no_knn_weights, no_knn_tau, default_cthr
        )

    saved_candidates: dict[str, str] = {}
    for cname, ens_obj in cand_ensembles.items():
        cdir = ckpt_dir / cname
        if (cdir / "ensemble_config.json").is_file():
            saved_candidates[cname] = str((cdir / "ensemble_config.json").relative_to(root))
        else:
            cfg_p = ens_obj.save(
                output_dir=cdir,
                project_root=root,
                calibration_summary=cal_full_report,
                optimization_summary={
                    "candidate_name": cname,
                    "tuning_metrics": tune_suite.get(cname),
                    "held_out_eval_metrics": eval_suite.get(cname),
                },
                exist_ok=True,
            )
            saved_candidates[cname] = str(cfg_p.relative_to(root))

    # Verify reload round-trip on ENS02_fixed_balanced and ENS03_class_balanced
    for verify_key in ("ENS02_fixed_balanced", "ENS03_class_balanced"):
        if verify_key in saved_candidates:
            reloaded = AdaptiveEnsemble.load(root / saved_candidates[verify_key], project_root=root, device=device)
            reloaded.reset_counters()

    # Sample 256 (bs=1) and 512 (bs=64) real patches from held_out_eval for NO-CACHE latency benchmark
    patches_256, bench_idx_256 = _sample_stratified_patches(cache, eval_idx, 256, dataset_root, seed=seed)
    patches_512, _ = _sample_stratified_patches(cache, eval_idx, 512, dataset_root, seed=seed + 1)

    # Verify strict Early Exit isolation via call counters on 64 real patches
    # Snapshot counters immediately before benchmark_multiple_configs mutates shared adapters/extractor
    probe_ens = cand_ensembles.get("ENS02_fixed_balanced") or next(iter(cand_ensembles.values()))
    probe_ens.reset_counters()
    probe_res = probe_ens.predict_batch(patches_256[:64])
    probe_fb = sum(1 for r in probe_res if not r["early_exit"])
    probe_counts = probe_ens.get_call_counts()
    probe_extracted_samples = int(probe_ens.feature_extractor.sample_count)
    probe_sample_counts = {
        "cnn": int(probe_ens.cnn_adapter.sample_count),
        "feature_extractor": probe_extracted_samples,
        **{
            k: int(getattr(probe_ens.secondary_adapters[k], "sample_count", 0))
            if k in probe_ens.secondary_adapters
            else 0
            for k in ("knn", "svm", "rf")
        },
    }
    assert probe_extracted_samples == (0 if probe_fb == 0 or not probe_ens.active_secondary_keys else probe_fb), (
        f"Early Exit violation: fb={probe_fb}, extracted={probe_extracted_samples}"
    )

    adaptive_only = {k: v for k, v in cand_ensembles.items() if k != "ENS01_full_weighted_soft_voting"}
    bench_report = benchmark_multiple_configs(
        base_ensemble=cand_ensembles["ENS01_full_weighted_soft_voting"],
        named_configs=adaptive_only,
        patches_by_batch_size={1: patches_256, 64: patches_512},
        warmup_by_bs={1: 10, 64: 3},
        repeats_by_bs={1: 256, 64: 16},
        output_path=metrics_dir / "latency_benchmark.json",
    )
    bench_report["early_exit_call_counter_verification"] = {
        "tested_candidate": "ENS02_fixed_balanced",
        "n_patches": 64,
        "early_exit_samples": 64 - probe_fb,
        "fallback_samples": probe_fb,
        "feature_extractor_samples": probe_extracted_samples,
        "sample_counts": probe_sample_counts,
        "call_counts": probe_counts,
    }
    bench_report["benchmark_sample_class_counts"] = {
        CANONICAL_CLASS_NAMES[c]: int(np.sum(cache["y_true"][bench_idx_256] == c))
        for c in range(len(CANONICAL_CLASS_NAMES))
    }
    save_json_atomic(metrics_dir / "latency_benchmark.json", bench_report)

    bench_rows = []
    for bs_key, bmap in bench_report["results_by_batch_size"].items():
        for mname, minfo in bmap.items():
            bench_rows.append({
                "batch_size_group": bs_key,
                "method": mname,
                "batch_size": minfo["batch_size"],
                "repeats": minfo["repeats"],
                "e2e_mean_ms": minfo["end_to_end_ms"]["mean"],
                "e2e_median_ms": minfo["end_to_end_ms"]["median"],
                "e2e_p95_ms": minfo["end_to_end_ms"]["p95"],
                "e2e_p99_ms": minfo["end_to_end_ms"]["p99"],
                "per_patch_mean_ms": minfo["end_to_end_ms"]["per_patch_mean_ms"],
                "throughput_patches_per_sec": minfo["end_to_end_ms"]["throughput_patches_per_sec"],
                "model_only_mean_ms": minfo["model_only_ms"]["mean"],
                "early_exit_rate": minfo.get("early_exit_rate"),
                "fallback_rate": minfo.get("fallback_rate"),
                "average_active_models": minfo.get("average_active_models"),
                "latency_reduction_pct_vs_full": minfo.get("latency_reduction_pct_vs_full_ensemble"),
                "early_exit_branch_ms_mean": (minfo.get("early_exit_branch_ms") or {}).get("mean"),
                "fallback_branch_ms_mean": (minfo.get("fallback_branch_ms") or {}).get("mean"),
            })
    pd.DataFrame(bench_rows).to_csv(metrics_dir / "latency_benchmark_summary.csv", index=False)
    stage_timings["stage8_save_benchmark_s"] = round(time.perf_counter() - t8, 3)

    # ------------------------------------------------------------------
    # Stage 9b: Plots, Summary JSON, and Markdown Report
    # ------------------------------------------------------------------
    t9 = time.perf_counter()
    plot_keys = [
        "base_knn", "base_svm", "base_rf", "base_cnn",
        "ENS01_full_weighted_soft_voting",
        "ENS02_fixed_balanced", "ENS03_class_balanced", "ENS04_fixed_balanced_no_calibration",
    ]
    plot_suite = {k: eval_suite[k] for k in plot_keys if k in eval_suite}
    saved_figs = generate_ensemble_plots(
        figures_dir=figures_dir,
        ens_comparison=plot_suite,
        calibration_report=cal_full_report,
        y_true=cache_eval["y_true"],
        cnn_probs_cal=cal_eval["cnn"],
        fixed_sweep=fixed_sweep,
        benchmark_summary=bench_report,
        class_names=CANONICAL_CLASS_NAMES,
    )

    total_runtime_s = round(time.perf_counter() - t_total0, 3)
    run_summary = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": total_runtime_s,
        "stage_timings_seconds": {**stage_timings, "stage9_plots_report_s": round(time.perf_counter() - t9, 3)},
        "dataset_split": "val_only_test_locked",
        "n_val_samples": int(len(y_val)),
        "cache_reused": cache_reused,
        "saved_candidate_configs": saved_candidates,
        "saved_figures": [str(p.relative_to(root)) for p in saved_figs],
        "svm_raw_vs_margin_argmax_agreement": svm_margin_match,
    }
    save_json_atomic(metrics_dir / "run_summary.json", run_summary)

    # Generate experiment_report.md
    _write_experiment_report(
        report_path=metrics_dir / "experiment_report.md",
        run_id=run_id,
        env_audit=env_audit,
        base_full_val=base_full_val,
        comp_full=comp_full,
        comp_eval=comp_eval,
        val_splits=val_splits,
        cal_summary=cal_full_report,
        weight_opt=compact_weights,
        eval_suite=eval_suite,
        tune_suite=tune_suite,
        eval_interior_suite=eval_interior_suite,
        bench_report=bench_report,
        saved_candidates=saved_candidates,
        saved_figs=[str(p.relative_to(root)) for p in saved_figs],
        run_summary=run_summary,
    )
    print(f"[DONE] Official experiment '{run_id}' finished in {total_runtime_s:.2f}s.")
    return run_summary


def _write_experiment_report(
    report_path: Path,
    run_id: str,
    env_audit: Mapping[str, Any],
    base_full_val: Mapping[str, Any],
    comp_full: Mapping[str, Any],
    comp_eval: Mapping[str, Any],
    val_splits: Mapping[str, Any],
    cal_summary: Mapping[str, Any],
    weight_opt: Mapping[str, Any],
    eval_suite: Mapping[str, Any],
    tune_suite: Mapping[str, Any],
    eval_interior_suite: Mapping[str, Any] | None,
    bench_report: Mapping[str, Any],
    saved_candidates: Mapping[str, str],
    saved_figs: Sequence[str],
    run_summary: Mapping[str, Any],
) -> None:
    """Write comprehensive Markdown report with all tables for analysis and course report."""
    lines: list[str] = [
        f"# Báo cáo Thực nghiệm Chính thức: Adaptive Ensemble (`{run_id}`)",
        "",
        f"- **Thời gian chạy:** `{run_summary['timestamp']}` (Tổng thời gian: `{run_summary['total_runtime_seconds']:.2f}s`)",
        f"- **Phần cứng:** GPU `{env_audit['gpu'].get('gpu_name')}`, CPU `{env_audit['cpu_cores']}` cores, Python `{env_audit['python_version']}`",
        "- **Phạm vi dữ liệu:** Toàn bộ `32,940` patches Validation của `rugd_hard_surface_data` (**tập Test hoàn toàn bị khóa, không truy cập**).",
        "",
        "## 1. Tái lập Base Models trên toàn bộ Validation (32,940 mẫu)",
        "",
        "| Model | Accuracy | Macro-F1 | Balanced Acc | HS Precision | HS Recall | HS F1 | Gravel -> HS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("cnn_exp06", "random_forest", "svm_raw_predict", "svm_margin_argmax", "knn"):
        m = base_full_val[k]
        hs = m["hard_surface_metrics"]
        cr = m["critical_error_counts"]
        lines.append(
            f"| `{k}` | {m['accuracy']*100:.4f}% | {m['macro_f1']*100:.4f}% | {m['balanced_accuracy']*100:.4f}% | "
            f"{hs['precision']*100:.4f}% | {hs['recall']*100:.4f}% | {hs['f1']*100:.4f}% | {cr['gravel_to_hard_surface']} |"
        )

    lines.extend([
        "",
        f"> Ghi chú SVM: `predict()` gốc vs `argmax(decision_function)` trùng khớp `{base_full_val['svm_raw_vs_margin_argmax_agreement']*100:.4f}%`.",
        "",
        "## 2. Phân tích Bổ trợ (Model Complementarity — Toàn bộ 32,940 mẫu Val)",
        "",
        f"- **Oracle Accuracy:** `{comp_full['oracle_accuracy']*100:.4f}%`",
        f"- **CNN sai tổng cộng:** `{comp_full['cnn_wrong_total']}` mẫu — trong đó RF sửa đúng `{comp_full['cnn_wrong_rf_right']}`, SVM sửa đúng `{comp_full['cnn_wrong_svm_right']}`, KNN sửa đúng `{comp_full['cnn_wrong_knn_right']}`, ít nhất 1 mô hình phụ sửa đúng `{comp_full['cnn_wrong_any_secondary_right']}`.",
        f"- **Cả 4 mô hình cùng sai:** `{comp_full['all_models_wrong_count']}` (`{comp_full['all_models_wrong_rate']*100:.2f}%`).",
        f"- **217 lỗi Gravel -> Hard Surface của CNN:** RF sửa `{comp_full['gravel_to_hard_surface_analysis']['repaired_by_rf']}`, "
        f"SVM sửa `{comp_full['gravel_to_hard_surface_analysis']['repaired_by_svm']}`, "
        f"KNN sửa `{comp_full['gravel_to_hard_surface_analysis']['repaired_by_knn']}`, "
        f"ít nhất 1 mô hình phụ sửa `{comp_full['gravel_to_hard_surface_analysis']['repaired_by_any_secondary']}`.",
        f"- **CNN Confidence mean/median (đúng vs sai):** đúng `{comp_full['cnn_confidence_correct']['mean']:.4f}`/`{comp_full['cnn_confidence_correct']['median']:.4f}`, "
        f"sai `{comp_full['cnn_confidence_incorrect']['mean']:.4f}`/`{comp_full['cnn_confidence_incorrect']['median']:.4f}`.",
        "",
        "## 3. Phân chia Validation Subsets & Probability Calibration",
        "",
        f"- **Chiến lược chia:** `{val_splits['strategy']}` (20 khối frame liên tục/sequence, 0 frame trùng lặp).",
    ])
    for sname in ("calibration", "tuning", "eval"):
        sinfo = val_splits["subsets"][sname]
        lines.append(f"  - `{sname}`: `N={sinfo['count']}` | classes=`{sinfo['class_counts']}`")

    lines.extend([
        "",
        "| Model | Calibration Method | NLL Before (Eval) | NLL After (Eval) | ECE Before (Eval) | ECE After (Eval) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for mname in ("cnn", "svm", "rf", "knn"):
        cinfo = cal_summary[mname]
        bkey = "before" if "before" in cinfo else ("before_uncalibrated_softmax" if "before_uncalibrated_softmax" in cinfo else "before_native")
        lines.append(
            f"| `{mname.upper()}` | `{cinfo['selected_method']}` | {cinfo[bkey]['nll']:.4f} | {cinfo['after']['nll']:.4f} | "
            f"{cinfo[bkey]['ece']:.4f} | {cinfo['after']['ece']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Tối ưu Trọng số Weighted Soft Voting (Tuning Subset)",
        "",
        "| Rank | w_cnn | w_knn | w_svm | w_rf | Macro-F1 | Accuracy | HS Precision | HS Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for idx, r in enumerate(weight_opt["top_10_candidates"], start=1):
        w = r["weights"]
        lines.append(
            f"| {idx} | {w['cnn']:.2f} | {w['knn']:.2f} | {w['svm']:.2f} | {w['rf']:.2f} | "
            f"{r['macro_f1']*100:.4f}% | {r['accuracy']*100:.4f}% | {r['hard_surface_precision']*100:.4f}% | {r['hard_surface_recall']*100:.4f}% |"
        )

    eq = weight_opt["equal_weights_result"]
    nk = weight_opt["zero_weight_ablations"]["without_knn"]
    lines.extend([
        "",
        f"- **Equal Soft Voting (0.25 mỗi mô hình):** Macro-F1 = `{eq['macro_f1']*100:.4f}%`, HS Precision = `{eq['hard_surface_precision']*100:.4f}%`.",
        f"- **Best without KNN (`w_knn=0`):** `{nk['weights']}` -> Macro-F1 = `{nk['macro_f1']*100:.4f}%`, HS Precision = `{nk['hard_surface_precision']*100:.4f}%`.",
        "",
        "## 5. So sánh trên Held-out Ensemble Evaluation Subset (N = 9,320)",
        "",
        "| Method | Accuracy | Macro-F1 | Balanced Acc | HS Precision | HS Recall | HS F1 | Early Exit | Avg Models | Net Fix | Gravel->HS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mname, m in eval_suite.items():
        hs = m["hard_surface_metrics"]
        cr = m["critical_error_counts"]
        ad = m["adaptive"]
        lines.append(
            f"| `{mname}` | {m['accuracy']*100:.2f}% | {m['macro_f1']*100:.2f}% | {m['balanced_accuracy']*100:.2f}% | "
            f"{hs['precision']*100:.2f}% | {hs['recall']*100:.2f}% | {hs['f1']*100:.2f}% | "
            f"{ad['early_exit_rate']*100:.1f}% | {ad['average_active_models']:.2f} | {ad['net_error_reduction']} | {cr['gravel_to_hard_surface']} |"
        )

    lines.extend([
        "",
        "## 6. Benchmark Inference Thực tế (Live Patches, KHÔNG dùng Prediction Cache)",
        "",
        "| Batch Size | Method | E2E Mean (ms) | E2E P95 (ms) | Throughput (patch/s) | Model-only Mean (ms) | Actual EE Rate | Avg Active Models |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for bs_key, bmap in bench_report["results_by_batch_size"].items():
        for mname, minfo in bmap.items():
            lines.append(
                f"| {bs_key} | `{mname}` | {minfo['end_to_end_ms']['mean']:.2f} | {minfo['end_to_end_ms']['p95']:.2f} | "
                f"{minfo['end_to_end_ms']['throughput_patches_per_sec']:.1f} | {minfo['model_only_ms']['mean']:.2f} | "
                f"{minfo.get('early_exit_rate', 0.0)*100:.1f}% | {minfo.get('average_active_models', 1.0):.2f} |"
            )

    lines.extend(["", "## 7. Checkpoint ứng viên & Biểu đồ đã lưu", ""])
    for k, v in saved_candidates.items():
        lines.append(f"- Candidate `{k}`: `{v}`")
    for p in saved_figs:
        lines.append(f"- Figure: `{p}`")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official Adaptive Ensemble experiment on full Validation.")
    parser.add_argument("--run-id", default="adaptive_ens_rugd_hs_v1", help="Experiment run ID.")
    args = parser.parse_args()
    run_official_experiment(run_id=args.run_id)


if __name__ == "__main__":
    main()
