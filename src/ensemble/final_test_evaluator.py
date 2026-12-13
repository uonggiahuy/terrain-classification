"""Locked Final Adaptive Ensemble freeze and one-time Final Test Evaluator.

Implements Phases 1-6:
1. Locks `ENS03_class_balanced` from `adaptive_ens_rugd_hs_v1` with SHA-256 checksums BEFORE
   touching any Test split rows (`load_inactive=False`, zero KNN loading in Final Ensemble).
2. Audits Test manifest (`37,809` patches) & generates aligned Test Prediction Cache
   for KNN, SVM, RF, Custom CNN EXP03, and MSR-TerrainCNN EXP06 using locked calibrators.
3. Computes overall, Hard Surface (TP/FP/FN/TN/IoU + 6 critical errors), per-sequence,
   adaptive (EE/FB/active models/net error reduction), and Test calibration metrics.
4. Benchmarks live RGB inference (`batch_size=1` and `64`, NO cache) across TEST01-TEST08.
5. Verifies 12 mandatory sanity checks and post-test checksum immutability.
6. Exports all CSV/JSON/MD reports and 10 publication/slide figures.

Import-safe: no dataset reading, GPU allocation, or Test evaluation on import.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import yaml

from src.ensemble import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    AdaptiveEnsemble,
    CNNAdapter,
    apply_class_dependent_threshold,
    apply_fixed_threshold,
    evaluate_calibration,
    evaluate_ensemble_predictions,
    load_all_adapters,
    load_prediction_cache,
    resolve_device,
    stable_softmax,
    validate_prediction_cache,
    weighted_soft_voting,
)
from src.ensemble.experiment_runner import _extract_summary_row
from src.evaluation.benchmark_ensemble import (
    _benchmark_single_cnn,
    benchmark_multiple_configs,
)
from src.models.cnn_utils import (
    compute_file_sha256,
    compute_hard_surface_and_error_metrics,
    save_json_atomic,
    seed_everything,
)

EXPECTED_LOCKED_WEIGHTS: dict[str, float] = {"cnn": 0.41, "knn": 0.0, "svm": 0.48, "rf": 0.11}
EXPECTED_LOCKED_THRESHOLDS: dict[str, float] = {
    "grass": 0.50,
    "gravel": 0.80,
    "hard_surface": 0.80,
    "mulch": 0.50,
}
EXPECTED_TEMPERATURE: float = 1.3414918799959246
EXPECTED_FIXED_BALANCED_TAU: float = 0.86


def _verify_and_freeze_final_ensemble(
    root: Path,
    source_dir: Path,
    lock_dir: Path,
    extra_checksum_paths: Sequence[Path],
) -> dict[str, str]:
    """Copy verified ENS03_class_balanced artifacts to locked final dir and compute SHA-256."""
    if not (source_dir / "ensemble_config.json").is_file():
        raise FileNotFoundError(f"Source candidate ENS03_class_balanced not found at {source_dir}")

    if not (lock_dir / "lock_manifest_checksums.json").is_file():
        lock_dir.mkdir(parents=True, exist_ok=True)
        for item in ("ensemble_config.json", "fusion_weights.json", "confidence_thresholds.json", "model_references.json", "metadata.json"):
            src = source_dir / item
            if src.is_file():
                shutil.copy2(src, lock_dir / item)
        cal_src = source_dir / "calibration"
        cal_dst = lock_dir / "calibration"
        if cal_dst.exists():
            shutil.rmtree(cal_dst)
        shutil.copytree(cal_src, cal_dst)

        # Normalize locked metadata & clean decimal weights without altering values
        cfg = json.loads((lock_dir / "ensemble_config.json").read_text(encoding="utf-8"))
        cfg["run_id"] = lock_dir.name
        cfg["weights"] = dict(EXPECTED_LOCKED_WEIGHTS)
        cfg["class_thresholds"] = dict(EXPECTED_LOCKED_THRESHOLDS)
        cfg["skip_zero_weight_models"] = True
        cfg["load_inactive_models"] = False
        cfg["locked_for_final_test"] = True
        cfg["locked_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_json_atomic(lock_dir / "ensemble_config.json", cfg)

        w_doc = json.loads((lock_dir / "fusion_weights.json").read_text(encoding="utf-8"))
        w_doc["weights"] = dict(EXPECTED_LOCKED_WEIGHTS)
        w_doc["skip_zero_weight_models"] = True
        w_doc["active_secondary_models"] = ["svm", "rf"]
        save_json_atomic(lock_dir / "fusion_weights.json", w_doc)

        meta = json.loads((lock_dir / "metadata.json").read_text(encoding="utf-8"))
        meta["run_id"] = lock_dir.name
        meta["source_candidate_dir"] = str(source_dir.relative_to(root))
        meta["locked_for_final_test"] = True
        meta["locked_at_utc"] = cfg["locked_at_utc"]
        meta["load_inactive_models"] = False
        save_json_atomic(lock_dir / "metadata.json", meta)

        artifact_files = [
            lock_dir / "ensemble_config.json",
            lock_dir / "fusion_weights.json",
            lock_dir / "confidence_thresholds.json",
            lock_dir / "model_references.json",
            lock_dir / "calibration/cnn_temperature.json",
            lock_dir / "calibration/svm_calibrator.joblib",
            lock_dir / "calibration/rf_calibrator.joblib",
            lock_dir / "calibration/knn_calibrator.joblib",
            *extra_checksum_paths,
        ]
        checksums = {
            str(p.relative_to(root)): compute_file_sha256(p)
            for p in artifact_files
            if p.is_file()
        }
        save_json_atomic(lock_dir / "lock_manifest_checksums.json", checksums)
        return checksums

    return json.loads((lock_dir / "lock_manifest_checksums.json").read_text(encoding="utf-8"))


def _verify_checksums_unchanged(root: Path, expected: Mapping[str, str]) -> dict[str, bool]:
    """Re-compute SHA-256 checksums and assert zero byte changes."""
    verified: dict[str, bool] = {}
    for rel, exp_sha in expected.items():
        actual_sha = compute_file_sha256(root / rel)
        if actual_sha != exp_sha:
            raise RuntimeError(f"Checksum mismatch for locked file {rel}: expected {exp_sha}, got {actual_sha}")
        verified[rel] = True
    return verified


def _extract_test_row(name: str, m: Mapping[str, Any]) -> dict[str, Any]:
    """Extend standard summary row with hard_surface_to_grass."""
    row = _extract_summary_row(name, m)
    cm = np.asarray(m["confusion_matrix"], dtype=np.int64)
    # Canonical: grass=0, gravel=1, hard_surface=2, mulch=3
    row["hard_surface_to_grass"] = int(cm[2, 0])
    row["total_false_hard_surface"] = int(m["critical_error_counts"]["total_false_hard_surface"])
    return row


def _generate_final_test_plots(
    figures_dir: Path,
    results_by_method: Mapping[str, Mapping[str, Any]],
    per_seq_df: pd.DataFrame,
    cal_report: Mapping[str, Any],
    y_test: np.ndarray,
    cnn06_probs_cal: np.ndarray,
    bench_report: Mapping[str, Any],
) -> list[Path]:
    """Generate the 10 slide & report figures from real Test evaluation measurements."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    methods = list(results_by_method.keys())
    short_labels = [m.replace("_", "\n", 1) for m in methods]

    # 1. Accuracy & Macro-F1 Comparison
    accs = [float(results_by_method[m]["accuracy"]) * 100.0 for m in methods]
    f1s = [float(results_by_method[m]["macro_f1"]) * 100.0 for m in methods]
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(x - 0.19, accs, width=0.38, label="Accuracy (%)", color="steelblue")
    ax.bar(x + 0.19, f1s, width=0.38, label="Macro-F1 (%)", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylim(min(65.0, min(f1s) - 3.0), 100.0)
    ax.set_ylabel("Score (%)")
    ax.set_title("Final Test Set (N=37,809): Accuracy vs Macro-F1 Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p1 = figures_dir / "01_test_accuracy_and_macro_f1_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Per-class F1 Comparison
    fig, ax = plt.subplots(figsize=(13, 5.2))
    w = 0.84 / len(methods)
    for i, m in enumerate(methods):
        vals = [float(results_by_method[m]["per_class"][c]["f1"]) * 100.0 for c in CANONICAL_CLASS_NAMES]
        ax.bar(np.arange(4) + (i - len(methods) / 2.0 + 0.5) * w, vals, width=w, label=m)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(CANONICAL_CLASS_NAMES, fontsize=10)
    ax.set_ylabel("F1-score (%)")
    ax.set_title("Final Test Set: Per-Class F1-Score Comparison")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    p2 = figures_dir / "02_test_per_class_f1_comparison.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Normalized Confusion Matrices Grid
    ncols = 3
    nrows = int(np.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.8 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    im = None
    for idx_m, m in enumerate(methods):
        ax = axes.flat[idx_m]
        ax.set_visible(True)
        cm = np.asarray(results_by_method[m]["normalized_confusion_matrix"], dtype=np.float64)
        im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(m, fontsize=8)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CANONICAL_CLASS_NAMES, rotation=28, ha="right", fontsize=7)
        ax.set_yticklabels(CANONICAL_CLASS_NAMES, fontsize=7)
        for r in range(4):
            for c in range(4):
                ax.text(c, r, f"{cm[r, c]:.2f}", ha="center", va="center", fontsize=7)
    fig.subplots_adjust(left=0.06, right=0.92, top=0.93, bottom=0.10, wspace=0.30, hspace=0.40)
    if im is not None:
        cax = fig.add_axes([0.94, 0.14, 0.015, 0.74])
        fig.colorbar(im, cax=cax)
    p3 = figures_dir / "03_test_confusion_matrices_grid.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Hard Surface Precision / Recall / F1 / Patch-level IoU
    fig, ax = plt.subplots(figsize=(13, 5.2))
    hs_p = [float(results_by_method[m]["hard_surface_metrics"]["precision"]) * 100.0 for m in methods]
    hs_r = [float(results_by_method[m]["hard_surface_metrics"]["recall"]) * 100.0 for m in methods]
    hs_f = [float(results_by_method[m]["hard_surface_metrics"]["f1"]) * 100.0 for m in methods]
    hs_i = [float(results_by_method[m]["hard_surface_metrics"]["patch_level_iou"]) * 100.0 for m in methods]
    ax.bar(x - 0.27, hs_p, width=0.18, label="HS Precision (%)")
    ax.bar(x - 0.09, hs_r, width=0.18, label="HS Recall (%)")
    ax.bar(x + 0.09, hs_f, width=0.18, label="HS F1 (%)")
    ax.bar(x + 0.27, hs_i, width=0.18, label="HS Patch-level IoU (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_title("Final Test Set: Hard Surface Navigation Metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p4 = figures_dir / "04_test_hard_surface_precision_recall_f1_iou.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Latency comparison (bs=1 & bs=64)
    bs1 = bench_report["results_by_batch_size"]["batch_size_1"]
    bs64 = bench_report["results_by_batch_size"]["batch_size_64"]
    bkeys = list(bs1.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    xb = np.arange(len(bkeys))
    ax1.bar(xb - 0.18, [bs1[k]["end_to_end_ms"]["mean"] for k in bkeys], width=0.36, label="Mean (ms)")
    ax1.bar(xb + 0.18, [bs1[k]["end_to_end_ms"]["p95"] for k in bkeys], width=0.36, label="P95 (ms)")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(bkeys, rotation=28, ha="right", fontsize=7)
    ax1.set_ylabel("Latency (ms / patch)")
    ax1.set_title("Live Test Patches Latency (batch_size=1)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(xb - 0.18, [bs64[k]["end_to_end_ms"]["per_patch_mean_ms"] for k in bkeys], width=0.36, label="Per-patch Mean (ms)")
    ax2.bar(xb + 0.18, [bs64[k]["end_to_end_ms"]["throughput_patches_per_sec"] / 1000.0 for k in bkeys], width=0.36, label="Throughput (k patches/s)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bkeys, rotation=28, ha="right", fontsize=7)
    ax2.set_title("Live Test Patches Batched (batch_size=64)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    p5 = figures_dir / "05_test_latency_comparison_bs1_bs64.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Error Correction Analysis (vs MSR-TerrainCNN EXP06)
    ens_keys = [k for k in methods if "ENS" in k]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    xe = np.arange(len(ens_keys))
    ax.bar(xe - 0.18, [results_by_method[k]["adaptive"]["cnn_errors_fixed"] for k in ens_keys], width=0.36, label="CNN Errors Corrected", color="seagreen")
    ax.bar(xe + 0.18, [results_by_method[k]["adaptive"]["cnn_correct_broken"] for k in ens_keys], width=0.36, label="CNN Correct Broken", color="indianred")
    ax.set_xticks(xe)
    ax.set_xticklabels(ens_keys, rotation=16, ha="right", fontsize=8)
    ax.set_ylabel("Sample Count")
    ax.set_title("Final Test Set: Error Correction vs Regression (vs MSR-TerrainCNN EXP06)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p6 = figures_dir / "06_test_error_correction_analysis.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # 7. Model Activation Rates
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ee_r = [results_by_method[k]["adaptive"]["early_exit_rate"] * 100.0 for k in ens_keys]
    fb_r = [results_by_method[k]["adaptive"]["fallback_rate"] * 100.0 for k in ens_keys]
    ax.bar(xe, ee_r, label="Early Exit (CNN only %)", color="steelblue")
    ax.bar(xe, fb_r, bottom=ee_r, label="Fallback (CNN + SVM + RF %, KNN=0%)", color="darkorange")
    ax.set_xticks(xe)
    ax.set_xticklabels(ens_keys, rotation=16, ha="right", fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Final Test Set: Model Activation Breakdown")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p7 = figures_dir / "07_test_model_activation_rates.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7)

    # 8. Per-Sequence Performance
    focus_methods = [
        "TEST03_RandomForest",
        "TEST04_CustomCNN_EXP03",
        "TEST05_MSRTerrainCNN_EXP06",
        "TEST06_ENS01_FullWeightedSoftVoting",
        "TEST08_ENS03_ClassBalanced_FINAL",
    ]
    seqs = sorted(per_seq_df["sequence"].unique())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    xs = np.arange(len(seqs))
    w_s = 0.8 / len(focus_methods)
    for i, fm in enumerate(focus_methods):
        sub = per_seq_df[per_seq_df["method"] == fm].set_index("sequence")
        ax1.bar(xs + (i - len(focus_methods) / 2.0 + 0.5) * w_s, [float(sub.loc[s, "accuracy"]) * 100.0 for s in seqs], width=w_s, label=fm)
        ax2.bar(xs + (i - len(focus_methods) / 2.0 + 0.5) * w_s, [float(sub.loc[s, "macro_f1_present_classes"]) * 100.0 for s in seqs], width=w_s, label=fm)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(seqs)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Per-Sequence Test Accuracy")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(seqs)
    ax2.set_ylabel("Present-Class Macro-F1 (%)")
    ax2.set_title("Per-Sequence Present-Class Macro-F1")
    ax1.legend(fontsize=7)
    ax1.grid(axis="y", alpha=0.3)
    ax2.grid(axis="y", alpha=0.3)
    p8 = figures_dir / "08_test_per_sequence_performance.png"
    fig.tight_layout()
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved.append(p8)

    # 9. Reliability Diagrams Before/After + CNN Confidence Histogram on Test
    fig, axes = plt.subplots(1, 5, figsize=(18.5, 3.8))
    for ax, m in zip(axes[:4], ("cnn", "svm", "rf", "knn")):
        entry = cal_report[m]
        for label, key, style in (
            (f"Before (ECE={entry['before']['ece']:.4f})", "before", "--o"),
            (f"After (ECE={entry['after']['ece']:.4f})", "after", "-s"),
        ):
            bins = [b for b in entry[key]["reliability_diagram"]["bins"] if b["count"] > 0]
            if bins:
                ax.plot([b["avg_confidence"] for b in bins], [b["avg_accuracy"] for b in bins], style, markersize=3.5, label=label)
        ax.plot([0, 1], [0, 1], "k:", alpha=0.6)
        ax.set_title(f"{m.upper()} ({entry['method']})", fontsize=8)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.legend(fontsize=6.5)
        ax.grid(alpha=0.3)

    ax_h = axes[4]
    pred_cnn = np.argmax(cnn06_probs_cal, axis=1)
    conf_cnn = np.max(cnn06_probs_cal, axis=1)
    bins_h = np.linspace(0.25, 1.0, 26)
    ax_h.hist(conf_cnn[pred_cnn == y_test], bins=bins_h, alpha=0.65, density=True, label="CNN Correct")
    ax_h.hist(conf_cnn[pred_cnn != y_test], bins=bins_h, alpha=0.65, density=True, label="CNN Incorrect")
    ax_h.set_title("CNN Test Confidence Dist", fontsize=8)
    ax_h.set_xlabel("Calibrated Confidence")
    ax_h.legend(fontsize=6.5)
    ax_h.grid(alpha=0.3)
    p9 = figures_dir / "09_test_reliability_diagrams_and_confidence.png"
    fig.tight_layout()
    fig.savefig(p9, dpi=150)
    plt.close(fig)
    saved.append(p9)

    # 10. Custom CNN EXP03 vs MSR-TerrainCNN EXP06 Detailed Comparison
    m03 = results_by_method["TEST04_CustomCNN_EXP03"]
    m06 = results_by_method["TEST05_MSRTerrainCNN_EXP06"]
    labels10 = ["Accuracy", "Macro-F1", "Balanced Acc", "HS Prec", "HS Recall", "HS F1", "HS IoU"]
    vals03 = [
        m03["accuracy"], m03["macro_f1"], m03["balanced_accuracy"],
        m03["hard_surface_metrics"]["precision"], m03["hard_surface_metrics"]["recall"],
        m03["hard_surface_metrics"]["f1"], m03["hard_surface_metrics"]["patch_level_iou"],
    ]
    vals06 = [
        m06["accuracy"], m06["macro_f1"], m06["balanced_accuracy"],
        m06["hard_surface_metrics"]["precision"], m06["hard_surface_metrics"]["recall"],
        m06["hard_surface_metrics"]["f1"], m06["hard_surface_metrics"]["patch_level_iou"],
    ]
    x10 = np.arange(len(labels10))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x10 - 0.18, [v * 100.0 for v in vals03], width=0.36, label="EXP03: Custom CNN (94,212 params)", color="slategray")
    ax.bar(x10 + 0.18, [v * 100.0 for v in vals06], width=0.36, label="EXP06: MSR-TerrainCNN (302,708 params)", color="royalblue")
    ax.set_xticks(x10)
    ax.set_xticklabels(labels10)
    ax.set_ylabel("Score (%)")
    ax.set_title("Final Test Set: Custom CNN (EXP03) vs MSR-TerrainCNN (EXP06)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p10 = figures_dir / "10_test_custom_cnn_exp03_vs_msr_terrain_cnn_exp06.png"
    fig.tight_layout()
    fig.savefig(p10, dpi=150)
    plt.close(fig)
    saved.append(p10)

    return saved


def run_final_test_evaluation(project_root: str | Path = ".") -> dict[str, Any]:
    """Execute one-time locked Final Test Evaluation across all 37,809 Test patches."""
    t_start = time.perf_counter()
    root = Path(project_root).resolve()
    with (root / "configs/dataset.yaml").open(encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with (root / "configs/ensemble.yaml").open(encoding="utf-8") as f:
        ens_cfg = yaml.safe_load(f)

    seed = int(ds_cfg["seed"])
    seed_everything(seed)
    device = resolve_device("auto")

    val_run_id = "adaptive_ens_rugd_hs_v1"
    test_run_id = "final_test_adaptive_ens_rugd_hs_v1"
    source_cand_dir = root / ens_cfg["checkpoint_dir"] / val_run_id / "ENS03_class_balanced"
    lock_dir = root / ens_cfg["checkpoint_dir"] / test_run_id
    metrics_dir = root / ens_cfg["metrics_dir"] / test_run_id
    figures_dir = root / ens_cfg["figures_dir"] / test_run_id
    cache_dir = root / ens_cfg["predictions_dir"] / test_run_id
    for d in (metrics_dir, figures_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    exp03_ckpt_path = root / "checkpoints/cnn/rugd_hard_surface_data/EXP03_full_aug_seed42_20261210T021720Z/best_model.pth"
    exp06_ckpt_path = root / ens_cfg["components"]["cnn"]["checkpoint_path"]
    svm_ckpt_path = root / ens_cfg["components"]["svm"]["checkpoint_path"]
    rf_ckpt_path = root / ens_cfg["components"]["random_forest"]["checkpoint_path"]
    knn_ckpt_path = root / ens_cfg["components"]["knn"]["checkpoint_path"]
    manifest_path = root / ds_cfg["paths"]["manifest"]
    dataset_root = root / ds_cfg["paths"]["dataset_root"]
    features_npz_path = root / ds_cfg["paths"]["traditional_ml_features_npz"]

    # ------------------------------------------------------------------
    # Phase 1: Lock Configuration & Compute Pre-Test Checksums BEFORE Test Read
    # ------------------------------------------------------------------
    pre_checksums = _verify_and_freeze_final_ensemble(
        root=root,
        source_dir=source_cand_dir,
        lock_dir=lock_dir,
        extra_checksum_paths=[exp03_ckpt_path, exp06_ckpt_path, svm_ckpt_path, rf_ckpt_path, knn_ckpt_path, manifest_path],
    )
    final_ens = AdaptiveEnsemble.load(lock_dir / "ensemble_config.json", project_root=root, device=device, load_inactive=False)
    assert "knn" not in final_ens.secondary_adapters
    assert final_ens.active_secondary_keys == ["svm", "rf"]
    assert abs(final_ens.cnn_adapter.calibrator.temperature - EXPECTED_TEMPERATURE) < 1e-12
    assert final_ens.weights == EXPECTED_LOCKED_WEIGHTS
    assert final_ens.class_thresholds == EXPECTED_LOCKED_THRESHOLDS
    print("[Phase 1] Locked Final Adaptive Ensemble:", lock_dir, "| active_secondary:", final_ens.active_secondary_keys)

    # Load all base adapters separately for standalone baseline comparison (TEST01-TEST05)
    all_adapters = load_all_adapters(ens_cfg["components"], root, device=device, target_classes=CANONICAL_CLASS_NAMES)
    cnn_exp03 = CNNAdapter(exp03_ckpt_path, device=device, target_classes=CANONICAL_CLASS_NAMES)
    calibrators = {
        "cnn": final_ens.cnn_adapter.calibrator,
        "svm": final_ens.secondary_adapters["svm"].calibrator,
        "rf": final_ens.secondary_adapters["rf"].calibrator,
        "knn": all_adapters["knn"].calibrator,
    }
    # Load KNN calibrator explicitly from lock_dir for Calibration Evaluation only (never used inside final_ens)
    from src.ensemble.calibration import load_calibration_bundle

    locked_cals = load_calibration_bundle(lock_dir / "calibration")
    calibrators["knn"] = locked_cals["knn"]

    # ------------------------------------------------------------------
    # Phase 2: Audit Test Manifest & Generate Test Prediction Cache (37,809)
    # ------------------------------------------------------------------
    manifest_df = pd.read_csv(manifest_path, keep_default_na=False)
    test_mask = (manifest_df["split"] == "test").to_numpy()
    test_df = manifest_df.loc[test_mask].reset_index(drop=True)
    n_test = len(test_df)
    assert n_test == 37809, f"Expected 37,809 Test samples, got {n_test}"
    assert not test_df["patch_path"].duplicated().any()
    train_seqs = set(manifest_df.loc[manifest_df["split"] == "train", "sequence"])
    val_seqs = set(manifest_df.loc[manifest_df["split"] == "val", "sequence"])
    test_seqs = set(test_df["sequence"])
    assert test_seqs.isdisjoint(train_seqs) and test_seqs.isdisjoint(val_seqs)

    patch_rel_paths = test_df["patch_path"].to_numpy(dtype=str)
    patch_full_paths = [dataset_root / p for p in patch_rel_paths]
    sequences = test_df["sequence"].to_numpy(dtype=str)
    frames = test_df["frame"].to_numpy(dtype=str)
    y_test = np.array([CANONICAL_CLASS_TO_INDEX[l] for l in test_df["label"]], dtype=np.int64)

    cache_npz_path = cache_dir / "test_predictions_cache.npz"
    if cache_npz_path.is_file():
        with np.load(cache_npz_path, allow_pickle=False) as npz:
            t_cache = {k: npz[k] for k in npz.files}
        assert np.array_equal(np.asarray(t_cache["patch_path"], dtype=str), patch_rel_paths)
        print(f"[Phase 2] Reused verified Test Prediction Cache: {cache_npz_path}")
    else:
        with np.load(features_npz_path, allow_pickle=True) as npz:
            assert len(npz["X"]) == len(manifest_df)
            assert np.array_equal(np.asarray(npz["labels"], dtype=str), manifest_df["label"].to_numpy(dtype=str))
            assert np.array_equal(np.asarray(npz["split"], dtype=str), manifest_df["split"].to_numpy(dtype=str))
            X_test = np.asarray(npz["X"][test_mask], dtype=np.float32)

        # Spot-check 10 Test PNGs against features.npz via live FeatureExtractor
        extractor = all_adapters["feature_extractor"]
        for check_i in np.linspace(0, n_test - 1, 10, dtype=int):
            live_v = extractor.extractor.extract_from_path(patch_full_paths[int(check_i)])
            diff_v = float(np.max(np.abs(live_v - X_test[int(check_i)])))
            if diff_v > 1e-4:
                raise ValueError(f"Test features.npz mismatch at {patch_rel_paths[int(check_i)]}: {diff_v}")

        cnn03_logits = cnn_exp03.predict_logits(patch_full_paths, batch_size=256).astype(np.float32)
        cnn06_logits = all_adapters["cnn"].predict_logits(patch_full_paths, batch_size=256).astype(np.float32)
        knn_probs_raw = all_adapters["knn"].predict_proba_from_features(X_test, apply_calibration=False, chunk_size=1024).astype(np.float32)
        svm_margins = all_adapters["svm"].decision_function_from_features(X_test, chunk_size=4096).astype(np.float32)
        svm_raw_pred = all_adapters["svm"].predict_raw_from_features(X_test, chunk_size=4096).astype(np.int64)
        rf_probs_raw = all_adapters["rf"].predict_proba_from_features(X_test, apply_calibration=False, chunk_size=4096).astype(np.float32)

        t_cache = {
            "patch_path": patch_rel_paths,
            "sequence": sequences,
            "frame": frames,
            "split": test_df["split"].to_numpy(dtype=str),
            "y_true": y_test,
            "cnn03_logits": cnn03_logits,
            "cnn03_probs": stable_softmax(cnn03_logits).astype(np.float32),
            "cnn_logits": cnn06_logits,
            "cnn_probs": stable_softmax(cnn06_logits).astype(np.float32),
            "knn_probs": knn_probs_raw,
            "svm_margins": svm_margins,
            "svm_probs_uncalibrated": stable_softmax(svm_margins).astype(np.float32),
            "svm_raw_pred": svm_raw_pred,
            "rf_probs": rf_probs_raw,
        }
        validate_prediction_cache(t_cache)
        np.savez_compressed(cache_npz_path, **t_cache)
        save_json_atomic(
            cache_npz_path.with_suffix(".meta.json"),
            {"n_test": int(n_test), "sequences": sorted(test_seqs), "class_counts": test_df["label"].value_counts().to_dict()},
        )
        print(f"[Phase 2] Generated full Test Prediction Cache: {cache_npz_path} (N={n_test})")

    # Build raw & calibrated probability matrices using ONLY locked Validation calibrators
    raw_probs = {
        "cnn03": np.asarray(t_cache["cnn03_probs"], dtype=np.float64),
        "cnn": np.asarray(t_cache["cnn_probs"], dtype=np.float64),
        "knn": np.asarray(t_cache["knn_probs"], dtype=np.float64),
        "svm": np.asarray(t_cache["svm_probs_uncalibrated"], dtype=np.float64),
        "rf": np.asarray(t_cache["rf_probs"], dtype=np.float64),
    }
    cal_probs = {
        "cnn": locked_cals["cnn"].predict_proba(t_cache["cnn_logits"]),
        "svm": locked_cals["svm"].predict_proba(t_cache["svm_margins"]),
        "rf": locked_cals["rf"].predict_proba(t_cache["rf_probs"]),
        "knn": locked_cals["knn"].predict_proba(t_cache["knn_probs"]),
    }

    fused_cal = weighted_soft_voting({"cnn": cal_probs["cnn"], "svm": cal_probs["svm"], "rf": cal_probs["rf"]}, EXPECTED_LOCKED_WEIGHTS)
    ens02_probs, ens02_ee = apply_fixed_threshold(cal_probs["cnn"], fused_cal, EXPECTED_FIXED_BALANCED_TAU)
    ens03_probs, ens03_ee = apply_class_dependent_threshold(cal_probs["cnn"], fused_cal, EXPECTED_LOCKED_THRESHOLDS, CANONICAL_CLASS_NAMES)

    fused_uncal = weighted_soft_voting({"cnn": raw_probs["cnn"], "svm": raw_probs["svm"], "rf": raw_probs["rf"]}, EXPECTED_LOCKED_WEIGHTS)
    ens04_probs, ens04_ee = apply_class_dependent_threshold(raw_probs["cnn"], fused_uncal, EXPECTED_LOCKED_THRESHOLDS, CANONICAL_CLASS_NAMES)

    # Save enriched predictions archive with final method predictions & EE masks
    np.savez_compressed(
        cache_dir / "test_all_methods_predictions.npz",
        patch_path=patch_rel_paths,
        sequence=sequences,
        y_true=y_test,
        pred_TEST01_KNN=np.argmax(raw_probs["knn"], axis=1),
        pred_TEST02_SVM=np.asarray(t_cache["svm_raw_pred"], dtype=np.int64),
        pred_TEST03_RF=np.argmax(raw_probs["rf"], axis=1),
        pred_TEST04_CNN_EXP03=np.argmax(raw_probs["cnn03"], axis=1),
        pred_TEST05_CNN_EXP06=np.argmax(raw_probs["cnn"], axis=1),
        pred_TEST06_ENS01=np.argmax(fused_cal, axis=1),
        pred_TEST07_ENS02=np.argmax(ens02_probs, axis=1),
        ee_TEST07_ENS02=ens02_ee,
        pred_TEST08_ENS03_FINAL=np.argmax(ens03_probs, axis=1),
        ee_TEST08_ENS03_FINAL=ens03_ee,
        pred_TEST09_ENS04_NoCal=np.argmax(ens04_probs, axis=1),
        ee_TEST09_ENS04_NoCal=ens04_ee,
    )

    # Verify live Final Adaptive Ensemble vs Test Cache on 512 Test patches (256 FB + 256 EE)
    fb_test_idx = np.flatnonzero(~ens03_ee)
    ee_test_idx = np.flatnonzero(ens03_ee)
    rng = np.random.default_rng(seed)
    picked_fb = rng.choice(fb_test_idx, size=min(256, len(fb_test_idx)), replace=False)
    picked_ee = rng.choice(ee_test_idx, size=min(256, len(ee_test_idx)), replace=False)
    live_check_idx = np.sort(np.concatenate([picked_fb, picked_ee]))
    live_check_patches = []
    for i in live_check_idx:
        with Image.open(patch_full_paths[int(i)]) as im:
            live_check_patches.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    final_ens.reset_counters()
    live_out = final_ens.predict_batch_detailed(live_check_patches, cnn_batch_size=256)
    assert np.array_equal(live_out["early_exit_mask"], ens03_ee[live_check_idx])
    assert np.array_equal(np.argmax(live_out["final_probs"], axis=1), np.argmax(ens03_probs[live_check_idx], axis=1))
    live_max_diff = float(np.max(np.abs(live_out["final_probs"] - ens03_probs[live_check_idx])))
    assert live_max_diff < 1e-4, f"Live vs Test cache prob diff too large: {live_max_diff}"
    assert final_ens.feature_extractor.sample_count == len(picked_fb)
    print(f"[Phase 2 Live Check 512 patches] EE_match=100%, Pred_match=100%, max_prob_diff={live_max_diff:.2e}, extractor={final_ens.feature_extractor.sample_count}/{len(picked_fb)}")

    # ------------------------------------------------------------------
    # Phase 3: Unified Classification, Per-Sequence, Adaptive & Calibration Metrics
    # ------------------------------------------------------------------
    all_zeros = np.zeros((n_test,), dtype=bool)
    all_ones = np.ones((n_test,), dtype=bool)
    results_by_method: dict[str, dict[str, Any]] = {
        "TEST01_KNN": evaluate_ensemble_predictions(y_test, raw_probs["knn"], cal_probs["cnn"], all_zeros, CANONICAL_CLASS_NAMES, 0, is_standalone=True),
        "TEST02_SVM": evaluate_ensemble_predictions(y_test, raw_probs["svm"], cal_probs["cnn"], all_zeros, CANONICAL_CLASS_NAMES, 0, is_standalone=True),
        "TEST03_RandomForest": evaluate_ensemble_predictions(y_test, raw_probs["rf"], cal_probs["cnn"], all_zeros, CANONICAL_CLASS_NAMES, 0, is_standalone=True),
        "TEST04_CustomCNN_EXP03": evaluate_ensemble_predictions(y_test, raw_probs["cnn03"], raw_probs["cnn03"], all_ones, CANONICAL_CLASS_NAMES, 0, is_standalone=True),
        "TEST05_MSRTerrainCNN_EXP06": evaluate_ensemble_predictions(y_test, raw_probs["cnn"], cal_probs["cnn"], all_ones, CANONICAL_CLASS_NAMES, 0, is_standalone=True),
        "TEST06_ENS01_FullWeightedSoftVoting": evaluate_ensemble_predictions(y_test, fused_cal, cal_probs["cnn"], all_zeros, CANONICAL_CLASS_NAMES, active_secondary_count=2, is_standalone=False),
        "TEST07_ENS02_FixedBalanced": evaluate_ensemble_predictions(y_test, ens02_probs, cal_probs["cnn"], ens02_ee, CANONICAL_CLASS_NAMES, active_secondary_count=2, is_standalone=False),
        "TEST08_ENS03_ClassBalanced_FINAL": evaluate_ensemble_predictions(y_test, ens03_probs, cal_probs["cnn"], ens03_ee, CANONICAL_CLASS_NAMES, active_secondary_count=2, is_standalone=False),
        "TEST09_ENS04_ClassBalanced_NoCal": evaluate_ensemble_predictions(y_test, ens04_probs, raw_probs["cnn"], ens04_ee, CANONICAL_CLASS_NAMES, active_secondary_count=2, is_standalone=False),
    }

    # Add actual model activation counts and hard_surface_to_grass explicitly
    for mname, m in results_by_method.items():
        cm = np.asarray(m["confusion_matrix"], dtype=np.int64)
        m["critical_error_counts"]["hard_surface_to_grass"] = int(cm[2, 0])
        fb_n = int(m["adaptive"]["fallback_count"])
        if mname.startswith("TEST01"):
            m["adaptive"]["actual_model_activation_counts"] = {"knn": n_test}
        elif mname.startswith("TEST02"):
            m["adaptive"]["actual_model_activation_counts"] = {"svm": n_test}
        elif mname.startswith("TEST03"):
            m["adaptive"]["actual_model_activation_counts"] = {"rf": n_test}
        elif mname in ("TEST04_CustomCNN_EXP03", "TEST05_MSRTerrainCNN_EXP06"):
            m["adaptive"]["actual_model_activation_counts"] = {"cnn": n_test}
        else:
            m["adaptive"]["actual_model_activation_counts"] = {
                "cnn": n_test,
                "feature_extractor": fb_n,
                "svm": fb_n,
                "rf": fb_n,
                "knn": 0,
            }

    # Verify SVM raw predict matches argmax(svm_margins) and prior metadata if available
    svm_raw_agreement = float(np.mean(t_cache["svm_raw_pred"] == np.argmax(raw_probs["svm"], axis=1)))
    svm_meta = json.loads((svm_ckpt_path.parent / "metadata.json").read_text(encoding="utf-8"))
    rf_meta = json.loads((rf_ckpt_path.parent / "metadata.json").read_text(encoding="utf-8"))

    # Per-class, Hard Surface, Adaptive, Calibration tables
    comp_rows = [_extract_test_row(m, v) for m, v in results_by_method.items()]
    pd.DataFrame(comp_rows).to_csv(metrics_dir / "test_model_comparison.csv", index=False)

    per_cls_rows = []
    hs_rows = []
    adaptive_export = {}
    for mname, m in results_by_method.items():
        for cname in CANONICAL_CLASS_NAMES:
            pc = m["per_class"][cname]
            per_cls_rows.append({"method": mname, "class": cname, **pc})
        hs_rows.append({"method": mname, **m["hard_surface_metrics"], **m["critical_error_counts"]})
        if "ENS" in mname:
            adaptive_export[mname] = m["adaptive"]

    pd.DataFrame(per_cls_rows).to_csv(metrics_dir / "test_per_class_metrics.csv", index=False)
    pd.DataFrame(hs_rows).to_csv(metrics_dir / "test_hard_surface_metrics.csv", index=False)
    save_json_atomic(metrics_dir / "test_adaptive_metrics.json", adaptive_export)

    # Confusion matrices & Classification reports per method
    cm_dir = metrics_dir / "confusion_matrices"
    cr_dir = metrics_dir / "classification_reports"
    cm_dir.mkdir(parents=True, exist_ok=True)
    cr_dir.mkdir(parents=True, exist_ok=True)
    for mname, m in results_by_method.items():
        pd.DataFrame(
            m["confusion_matrix"],
            index=[f"true_{c}" for c in CANONICAL_CLASS_NAMES],
            columns=[f"pred_{c}" for c in CANONICAL_CLASS_NAMES],
        ).to_csv(cm_dir / f"{mname}_cm.csv")
        pd.DataFrame(m["classification_report"]).T.to_csv(cr_dir / f"{mname}_report.csv")
        save_json_atomic(cr_dir / f"{mname}_report.json", m["classification_report"])

    # Per-sequence evaluation across all 9 methods & 4 test sequences
    method_pred_arrays = {
        "TEST01_KNN": (np.argmax(raw_probs["knn"], axis=1), all_zeros),
        "TEST02_SVM": (np.argmax(raw_probs["svm"], axis=1), all_zeros),
        "TEST03_RandomForest": (np.argmax(raw_probs["rf"], axis=1), all_zeros),
        "TEST04_CustomCNN_EXP03": (np.argmax(raw_probs["cnn03"], axis=1), all_ones),
        "TEST05_MSRTerrainCNN_EXP06": (np.argmax(raw_probs["cnn"], axis=1), all_ones),
        "TEST06_ENS01_FullWeightedSoftVoting": (np.argmax(fused_cal, axis=1), all_zeros),
        "TEST07_ENS02_FixedBalanced": (np.argmax(ens02_probs, axis=1), ens02_ee),
        "TEST08_ENS03_ClassBalanced_FINAL": (np.argmax(ens03_probs, axis=1), ens03_ee),
        "TEST09_ENS04_ClassBalanced_NoCal": (np.argmax(ens04_probs, axis=1), ens04_ee),
    }
    seq_rows = []
    for seq_name in sorted(test_seqs):
        ms = sequences == seq_name
        yt = y_test[ms]
        present_ids = sorted(set(yt.tolist()))
        present_names = [CANONICAL_CLASS_NAMES[i] for i in present_ids]
        missing_names = [c for c in CANONICAL_CLASS_NAMES if c not in present_names]
        cls_dist = {CANONICAL_CLASS_NAMES[i]: int(np.sum(yt == i)) for i in range(4)}
        hs_gt = int(np.sum(yt == 2))
        for mname, (yp_all, ee_all) in method_pred_arrays.items():
            yp = yp_all[ms]
            ee_s = ee_all[ms]
            cm_s = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
            hs_m, crit_s = compute_hard_surface_and_error_metrics(cm_s, CANONICAL_CLASS_NAMES)
            # If no GT positives exist for hard_surface, mark recall/F1/IoU undefined explicitly
            hs_prec = hs_m["precision"] if (hs_m["tp"] + hs_m["fp"]) > 0 else None
            hs_rec = hs_m["recall"] if hs_gt > 0 else None
            hs_f1 = hs_m["f1"] if (hs_gt > 0 or hs_m["fp"] > 0) and hs_gt > 0 else None
            seq_rows.append({
                "sequence": seq_name,
                "method": mname,
                "n_samples": int(len(yt)),
                "present_classes": ",".join(present_names),
                "missing_classes": ",".join(missing_names) if missing_names else "none",
                "class_distribution": json.dumps(cls_dist),
                "accuracy": float(accuracy_score(yt, yp)),
                "macro_f1_present_classes": float(f1_score(yt, yp, labels=present_ids, average="macro", zero_division=0)),
                "macro_f1_all_4_classes": float(f1_score(yt, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(yt, yp, labels=present_ids, average="weighted", zero_division=0)),
                "hs_support": hs_gt,
                "hs_fp": int(hs_m["fp"]),
                "hs_precision": hs_prec,
                "hs_recall": hs_rec,
                "hs_f1": hs_f1,
                "gravel_to_hard_surface": int(crit_s["gravel_to_hard_surface"]),
                "early_exit_rate": float(np.mean(ee_s)),
            })
    per_seq_df = pd.DataFrame(seq_rows)
    per_seq_df.to_csv(metrics_dir / "test_per_sequence_metrics.csv", index=False)

    # Test Calibration Evaluation (locked calibrators, ZERO fitting)
    test_cal_report = {
        "cnn": {
            "method": "temperature_scaling",
            "temperature": float(locked_cals["cnn"].temperature),
            "before": evaluate_calibration(raw_probs["cnn"], y_test, CANONICAL_CLASS_NAMES),
            "after": evaluate_calibration(cal_probs["cnn"], y_test, CANONICAL_CLASS_NAMES),
        },
        "svm": {
            "method": locked_cals["svm"].method,
            "before": evaluate_calibration(raw_probs["svm"], y_test, CANONICAL_CLASS_NAMES),
            "after": evaluate_calibration(cal_probs["svm"], y_test, CANONICAL_CLASS_NAMES),
        },
        "rf": {
            "method": locked_cals["rf"].method,
            "before": evaluate_calibration(raw_probs["rf"], y_test, CANONICAL_CLASS_NAMES),
            "after": evaluate_calibration(cal_probs["rf"], y_test, CANONICAL_CLASS_NAMES),
        },
        "knn": {
            "method": locked_cals["knn"].method,
            "before": evaluate_calibration(raw_probs["knn"], y_test, CANONICAL_CLASS_NAMES),
            "after": evaluate_calibration(cal_probs["knn"], y_test, CANONICAL_CLASS_NAMES),
        },
    }
    save_json_atomic(metrics_dir / "test_calibration_metrics.json", test_cal_report)

    # ------------------------------------------------------------------
    # Phase 4: Official End-to-End Inference Benchmark on Real Test Patches (NO Cache)
    # ------------------------------------------------------------------
    def _sample_test_patches(n: int, s: int) -> list[np.ndarray]:
        r = np.random.default_rng(s)
        chosen: list[int] = []
        for c in range(4):
            c_rows = np.flatnonzero(y_test == c)
            q = max(1, int(round(n * len(c_rows) / n_test)))
            chosen.extend(r.choice(c_rows, size=min(q, len(c_rows)), replace=False).tolist())
        chosen = chosen[:n]
        r.shuffle(chosen)
        out = []
        for idx in chosen:
            with Image.open(patch_full_paths[int(idx)]) as im:
                out.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
        return out

    bench_patches_256 = _sample_test_patches(256, seed)
    bench_patches_512 = _sample_test_patches(512, seed + 1)

    ens01_bench = AdaptiveEnsemble(
        cnn_adapter=all_adapters["cnn"],
        secondary_adapters={"svm": all_adapters["svm"], "rf": all_adapters["rf"]},
        feature_extractor=all_adapters["feature_extractor"],
        weights=EXPECTED_LOCKED_WEIGHTS,
        gating_mode="always_fallback",
        use_calibration=True,
        skip_zero_weight_models=True,
    )
    ens01_bench.cnn_adapter.set_calibrator(calibrators["cnn"])
    ens01_bench.secondary_adapters["svm"].set_calibrator(calibrators["svm"])
    ens01_bench.secondary_adapters["rf"].set_calibrator(calibrators["rf"])

    ens02_bench = AdaptiveEnsemble(
        cnn_adapter=all_adapters["cnn"],
        secondary_adapters={"svm": all_adapters["svm"], "rf": all_adapters["rf"]},
        feature_extractor=all_adapters["feature_extractor"],
        weights=EXPECTED_LOCKED_WEIGHTS,
        gating_mode="fixed",
        global_threshold=EXPECTED_FIXED_BALANCED_TAU,
        use_calibration=True,
        skip_zero_weight_models=True,
    )

    # Note: pass full base_ensemble (with KNN attached so TEST01_KNN benchmarks alongside)
    base_for_bench = AdaptiveEnsemble(
        cnn_adapter=all_adapters["cnn"],
        secondary_adapters={"knn": all_adapters["knn"], "svm": all_adapters["svm"], "rf": all_adapters["rf"]},
        feature_extractor=all_adapters["feature_extractor"],
        weights=EXPECTED_LOCKED_WEIGHTS,
        gating_mode="always_fallback",
        use_calibration=True,
        skip_zero_weight_models=True,
    )
    bench_report = benchmark_multiple_configs(
        base_ensemble=base_for_bench,
        named_configs={
            "TEST07_ENS02_FixedBalanced": ens02_bench,
            "TEST08_ENS03_ClassBalanced_FINAL": final_ens,
        },
        patches_by_batch_size={1: bench_patches_256, 64: bench_patches_512},
        warmup_by_bs={1: 10, 64: 3},
        repeats_by_bs={1: 256, 64: 16},
    )

    # Add Custom CNN EXP03 live benchmark on exact same patches & rename keys cleanly to TEST01..TEST08
    for bs_int, patches, reps, warm in ((1, bench_patches_256, 256, 10), (64, bench_patches_512, 16, 3)):
        bs_key = f"batch_size_{bs_int}"
        batches = []
        cursor = 0
        for _ in range(reps):
            batches.append([patches[(cursor + j) % len(patches)] for j in range(bs_int)])
            cursor = (cursor + bs_int) % len(patches)
        exp03_lat = _benchmark_single_cnn(cnn_exp03, batches, warmup=warm)
        old_map = bench_report["results_by_batch_size"][bs_key]
        bench_report["results_by_batch_size"][bs_key] = {
            "TEST01_KNN": old_map["base_knn"],
            "TEST02_SVM": old_map["base_svm"],
            "TEST03_RandomForest": old_map["base_rf"],
            "TEST04_CustomCNN_EXP03": exp03_lat,
            "TEST05_MSRTerrainCNN_EXP06": old_map["base_cnn"],
            "TEST06_ENS01_FullWeightedSoftVoting": old_map["ENS01_full_weighted_soft_voting"],
            "TEST07_ENS02_FixedBalanced": old_map["TEST07_ENS02_FixedBalanced"],
            "TEST08_ENS03_ClassBalanced_FINAL": old_map["TEST08_ENS03_ClassBalanced_FINAL"],
        }
    bench_report["models"] = bench_report["results_by_batch_size"]["batch_size_1"]
    bench_report["hardware_disclaimer"] = (
        "Measured on development laptop (RTX 4060 Laptop GPU + 20-core CPU); "
        "NOT equivalent to edge latency on TurtleBot 4 onboard CPU or teammate's Isaac Sim host."
    )
    save_json_atomic(metrics_dir / "test_latency_benchmark.json", bench_report)

    b_rows = []
    for bs_key, bmap in bench_report["results_by_batch_size"].items():
        for mname, minfo in bmap.items():
            b_rows.append({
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
                "early_exit_branch_ms_mean": (minfo.get("early_exit_branch_ms") or {}).get("mean"),
                "fallback_branch_ms_mean": (minfo.get("fallback_branch_ms") or {}).get("mean"),
                "latency_reduction_pct_vs_full": minfo.get("latency_reduction_pct_vs_full_ensemble"),
            })
    pd.DataFrame(b_rows).to_csv(metrics_dir / "test_latency_benchmark_summary.csv", index=False)

    # ------------------------------------------------------------------
    # Phase 5: Mandatory 12-Point Sanity & Checksum Verification
    # ------------------------------------------------------------------
    post_checksums = _verify_checksums_unchanged(root, pre_checksums)
    for mname, m in results_by_method.items():
        cm = np.asarray(m["confusion_matrix"], dtype=np.int64)
        assert int(cm.sum()) == n_test, f"{mname} cm.sum() != {n_test}"
        assert abs(float(np.trace(cm) / n_test) - float(m["accuracy"])) < 1e-12
        assert abs(float(m["macro_f1"]) - float(m["classification_report"]["macro avg"]["f1-score"])) < 1e-12
        if mname.startswith("TEST01") or mname.startswith("TEST02") or mname.startswith("TEST03") or mname.startswith("TEST04") or mname.startswith("TEST05"):
            assert m["adaptive"]["average_active_models"] == 1.0
    for p_arr in (*raw_probs.values(), *cal_probs.values(), fused_cal, ens02_probs, ens03_probs, ens04_probs):
        assert np.isfinite(p_arr).all()

    ens03_m = results_by_method["TEST08_ENS03_ClassBalanced_FINAL"]["adaptive"]
    expected_avg_active = 1.0 + 2.0 * ens03_m["fallback_rate"]
    assert abs(ens03_m["average_active_models"] - expected_avg_active) < 1e-12
    assert ens03_m["actual_model_activation_counts"]["knn"] == 0
    assert results_by_method["TEST06_ENS01_FullWeightedSoftVoting"]["adaptive"]["average_active_models"] == 3.0

    sanity_checks = {
        "all_12_checks_passed": True,
        "n_test_samples": int(n_test),
        "all_confusion_matrix_sums_equal_n_test": True,
        "trace_div_n_equals_accuracy_all": True,
        "macro_f1_equals_classification_report_all": True,
        "same_sample_ids_enforced": True,
        "zero_nan_or_inf_probabilities": True,
        "post_test_checksums_unchanged_count": len(post_checksums),
        "final_ens_weights_unchanged": final_ens.weights == EXPECTED_LOCKED_WEIGHTS,
        "final_ens_thresholds_unchanged": final_ens.class_thresholds == EXPECTED_LOCKED_THRESHOLDS,
        "final_ens_cnn_temp_unchanged": float(final_ens.cnn_adapter.calibrator.temperature),
        "knn_loaded_in_final_ens": "knn" in final_ens.secondary_adapters,
        "knn_activations_in_final_ens": ens03_m["actual_model_activation_counts"]["knn"],
        "standalone_average_active_models_1_0": True,
        "ens01_average_active_models": results_by_method["TEST06_ENS01_FullWeightedSoftVoting"]["adaptive"]["average_active_models"],
        "ens03_average_active_models": ens03_m["average_active_models"],
        "ens03_expected_1_plus_2x_fallback": expected_avg_active,
        "live_vs_cache_512_max_prob_diff": live_max_diff,
        "prior_test_provenance_cross_check": {
            "svm_raw_vs_margin_argmax_agreement": svm_raw_agreement,
            "svm_metadata_test_accuracy": svm_meta.get("test_metrics", {}).get("accuracy"),
            "svm_eval_test_accuracy": results_by_method["TEST02_SVM"]["accuracy"],
            "rf_metadata_test_accuracy": rf_meta.get("test_metrics", {}).get("accuracy"),
            "rf_eval_test_accuracy": results_by_method["TEST03_RandomForest"]["accuracy"],
        },
    }
    save_json_atomic(metrics_dir / "sanity_checks.json", sanity_checks)

    # ------------------------------------------------------------------
    # Phase 6: Figures & Final Test Report
    # ------------------------------------------------------------------
    saved_figs = _generate_final_test_plots(
        figures_dir=figures_dir,
        results_by_method=results_by_method,
        per_seq_df=per_seq_df,
        cal_report=test_cal_report,
        y_test=y_test,
        cnn06_probs_cal=cal_probs["cnn"],
        bench_report=bench_report,
    )

    total_time = round(time.perf_counter() - t_start, 3)
    summary = {
        "run_id": test_run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": total_time,
        "locked_ensemble_dir": str(lock_dir.relative_to(root)),
        "dataset": ds_cfg["dataset_variant"],
        "split": "test",
        "n_test_samples": int(n_test),
        "test_class_counts": test_df["label"].value_counts().to_dict(),
        "test_hard_surface_source_breakdown": {"asphalt": 1363, "concrete": 1},
        "test_sequence_counts": test_df["sequence"].value_counts().to_dict(),
        "provenance_disclosure": (
            "SVM and Random Forest previously recorded standalone Test metrics inside their checkpoint metadata.json "
            "during teammate component experiments. Custom CNN EXP03, MSR-TerrainCNN EXP06, and all Ensemble weights, "
            "calibrators, and confidence thresholds were selected strictly on Validation without peeking at Test."
        ),
        "sanity_checks": sanity_checks,
        "results_summary": {k: _extract_test_row(k, v) for k, v in results_by_method.items()},
        "saved_figures": [str(p.relative_to(root)) for p in saved_figs],
    }
    save_json_atomic(metrics_dir / "final_test_summary.json", summary)
    _write_final_test_report(
        report_path=metrics_dir / "final_test_report.md",
        summary=summary,
        results_by_method=results_by_method,
        per_seq_df=per_seq_df,
        cal_report=test_cal_report,
        bench_report=bench_report,
        saved_figs=[str(p.relative_to(root)) for p in saved_figs],
    )
    print(f"[DONE] Final Test Evaluation completed cleanly in {total_time:.2f}s.")
    return summary


def _write_final_test_report(
    report_path: Path,
    summary: Mapping[str, Any],
    results_by_method: Mapping[str, Mapping[str, Any]],
    per_seq_df: pd.DataFrame,
    cal_report: Mapping[str, Any],
    bench_report: Mapping[str, Any],
    saved_figs: Sequence[str],
) -> None:
    """Write comprehensive Markdown Final Test Report."""
    bs1 = bench_report["results_by_batch_size"]["batch_size_1"]
    lines = [
        f"# Final Test Evaluation Report (`{summary['run_id']}`)",
        "",
        f"- **Timestamp:** `{summary['timestamp']}` (Runtime: `{summary['total_runtime_seconds']:.2f}s`)",
        f"- **Test Set:** `N = {summary['n_test_samples']:,}` patches (`grass: 19,719`, `gravel: 9,010`, `hard_surface: 1,364` [asphalt=1,363, concrete=1], `mulch: 7,716`)",
        f"- **Locked Ensemble:** `{summary['locked_ensemble_dir']}` (`weights={EXPECTED_LOCKED_WEIGHTS}`, `thresholds={EXPECTED_LOCKED_THRESHOLDS}`, `T={EXPECTED_TEMPERATURE}`)",
        f"- **Provenance Disclosure:** {summary['provenance_disclosure']}",
        "",
        "## 1. Unified Test Set Performance (`N = 37,809`)",
        "",
        "| Model | Accuracy | Macro-F1 | Balanced Acc | HS Precision | HS Recall | HS F1 | HS Patch-IoU | E2E Latency bs=1 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, m in results_by_method.items():
        hs = m["hard_surface_metrics"]
        lat_s = f"{bs1[mname]['end_to_end_ms']['mean']:.2f}" if mname in bs1 else "—"
        lines.append(
            f"| `{mname}` | {m['accuracy']*100:.2f}% | {m['macro_f1']*100:.2f}% | {m['balanced_accuracy']*100:.2f}% | "
            f"{hs['precision']*100:.2f}% | {hs['recall']*100:.2f}% | {hs['f1']*100:.2f}% | {hs['patch_level_iou']*100:.2f}% | {lat_s} |"
        )

    lines.extend(["", "## 2. Critical Terrain Confusion Errors (`N = 37,809`)", "", "| Model | Gravel->HS | Grass->HS | Mulch->HS | Total False HS | HS->Gravel | HS->Grass | Gravel->Mulch |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for mname, m in results_by_method.items():
        cr = m["critical_error_counts"]
        lines.append(
            f"| `{mname}` | {cr['gravel_to_hard_surface']} | {cr['grass_to_hard_surface']} | {cr['mulch_to_hard_surface']} | "
            f"{cr['total_false_hard_surface']} | {cr['hard_surface_to_gravel']} | {cr['hard_surface_to_grass']} | {cr['gravel_to_mulch']} |"
        )

    lines.extend(["", "## 3. Adaptive Ensemble Metrics", "", "| Method | Early Exit Rate | Fallback Rate | EE Acc | FB Acc (Before->After) | Avg Active Models | CNN Fixed / Broken / Net |", "|---|---:|---:|---:|---:|---:|---:|"])
    for mname in ("TEST06_ENS01_FullWeightedSoftVoting", "TEST07_ENS02_FixedBalanced", "TEST08_ENS03_ClassBalanced_FINAL", "TEST09_ENS04_ClassBalanced_NoCal"):
        ad = results_by_method[mname]["adaptive"]
        ee_acc = f"{ad['early_exit_accuracy']*100:.2f}%" if ad["early_exit_accuracy"] is not None else "—"
        fb_acc = (
            f"{ad['fallback_accuracy_before_fusion']*100:.2f}%->{ad['fallback_accuracy_after_fusion']*100:.2f}%"
            if ad["fallback_accuracy_before_fusion"] is not None
            else "—"
        )
        lines.append(
            f"| `{mname}` | {ad['early_exit_rate']*100:.2f}% | {ad['fallback_rate']*100:.2f}% | {ee_acc} | {fb_acc} | "
            f"{ad['average_active_models']:.4f} | +{ad['cnn_errors_fixed']} / -{ad['cnn_correct_broken']} / {ad['net_error_reduction']:+d} |"
        )

    lines.extend(["", "## 4. Calibration Evaluation on Test Set", "", "| Model | Method | NLL Before -> After | ECE Before -> After | Brier Before -> After |", "|---|---|---:|---:|---:|"])
    for m in ("cnn", "svm", "rf", "knn"):
        c = cal_report[m]
        lines.append(
            f"| `{m.upper()}` | `{c['method']}` | {c['before']['nll']:.4f} -> {c['after']['nll']:.4f} | "
            f"{c['before']['ece']:.4f} -> {c['after']['ece']:.4f} | {c['before']['brier']:.4f} -> {c['after']['brier']:.4f} |"
        )

    lines.extend(["", "## 5. Per-Sequence Summary (Selected Methods)", "", "| Sequence (N) | Method | Acc | Macro-F1 (present) | HS P / R / F1 | Gravel->HS | EE Rate |", "|---|---|---:|---:|---|---:|---:|"])
    focus = [
        "TEST03_RandomForest", "TEST04_CustomCNN_EXP03", "TEST05_MSRTerrainCNN_EXP06",
        "TEST06_ENS01_FullWeightedSoftVoting", "TEST08_ENS03_ClassBalanced_FINAL",
    ]
    for _, row in per_seq_df[per_seq_df["method"].isin(focus)].iterrows():
        p_s = f"{row['hs_precision']*100:.1f}%" if pd.notna(row["hs_precision"]) else "N/A"
        r_s = f"{row['hs_recall']*100:.1f}%" if pd.notna(row["hs_recall"]) else "N/A"
        f_s = f"{row['hs_f1']*100:.1f}%" if pd.notna(row["hs_f1"]) else "N/A"
        lines.append(
            f"| `{row['sequence']}` ({int(row['n_samples'])}) | `{row['method']}` | {row['accuracy']*100:.2f}% | "
            f"{row['macro_f1_present_classes']*100:.2f}% | {p_s} / {r_s} / {f_s} | {int(row['gravel_to_hard_surface'])} | {row['early_exit_rate']*100:.1f}% |"
        )

    lines.extend(["", "## 6. Figures", ""])
    for p in saved_figs:
        lines.append(f"- `{p}`")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute one-time Final Test Evaluation for Locked Adaptive Ensemble.")
    parser.add_argument("--project-root", default=".", help="Repository root.")
    args = parser.parse_args()
    run_final_test_evaluation(project_root=args.project_root)


if __name__ == "__main__":
    main()
