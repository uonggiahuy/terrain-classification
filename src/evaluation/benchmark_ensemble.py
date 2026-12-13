"""Real end-to-end latency and throughput benchmark for Terrain Ensemble & Base Models.

Evaluates live 64x64 RGB inference (NO prediction cache) across:
- KNN (feature extraction + L2_per_block + KNeighborsClassifier)
- SVM (feature extraction + StandardScaler/Nystroem/LinearSVC + margin calibrator)
- Random Forest (feature extraction + RandomForestClassifier + optional calibrator)
- MSR-TerrainCNN (RGB preprocessing + CNN forward + optional TemperatureScaler)
- Full Weighted Soft Voting (all 4 models + single feature extraction + fusion)
- Adaptive Ensemble (Tier 1 CNN + Confidence Gate + conditional fallback scatter)

Separates checkpoint loading time, model-only latency, and end-to-end latency
(including handcrafted feature extraction), with explicit warmup and CUDA sync.

Import-safe: no automatic checkpoint loading or dataset access on import.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.ensemble.adaptive_ensemble import AdaptiveEnsemble
from src.ensemble.model_adapters import (
    CNNAdapter,
    HandcraftedFeatureExtractorAdapter,
    KNNAdapter,
    RFAdapter,
    SVMAdapter,
    load_all_adapters,
)
from src.ensemble.weighted_voting import active_secondary_models, weighted_soft_voting
from src.models.cnn_utils import save_json_atomic


def _sync_if_cuda(device: torch.device | str | None) -> None:
    if device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _summarize_timings(samples_ms: Sequence[float], batch_size: int) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0, "std": 0.0, "throughput_patches_per_sec": 0.0}
    mean_ms = float(np.mean(arr))
    return {
        "mean": mean_ms,
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "std": float(np.std(arr)),
        "per_patch_mean_ms": float(mean_ms / max(1, int(batch_size))),
        "throughput_patches_per_sec": float((int(batch_size) * 1000.0) / mean_ms) if mean_ms > 0 else 0.0,
    }


def collect_runtime_environment(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Capture CPU, GPU, thread count, and PyTorch/OMP runtime settings."""
    dev = torch.device(device)
    info: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": int(os.cpu_count() or 1),
        "torch_num_threads": int(torch.get_num_threads()),
        "device": str(dev),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if (dev.type == "cuda" and torch.cuda.is_available()) else None,
        "torch_version": torch.__version__,
    }
    return info


def _benchmark_single_cnn(
    cnn: CNNAdapter,
    batches: list[list[np.ndarray]],
    warmup: int,
) -> dict[str, Any]:
    model_only_ms: list[float] = []
    end_to_end_ms: list[float] = []

    for w in range(min(warmup, len(batches))):
        _ = cnn.predict_proba(batches[w], apply_calibration=True)
        _sync_if_cuda(cnn.device)

    cnn.reset_counters()
    for patches in batches:
        _sync_if_cuda(cnn.device)
        t0 = time.perf_counter()
        tensor = cnn._prepare_batch_tensor(patches)
        _sync_if_cuda(cnn.device)
        t_prep = time.perf_counter()
        cnn.model.eval()
        with torch.inference_mode():
            logits = cnn.model(tensor).detach().cpu().numpy()
        _sync_if_cuda(cnn.device)
        t_fwd = time.perf_counter()
        _ = cnn.predict_proba_from_logits(logits, apply_calibration=True)
        t_end = time.perf_counter()
        model_only_ms.append((t_fwd - t_prep) * 1000.0)
        end_to_end_ms.append((t_end - t0) * 1000.0)

    bs = len(batches[0])
    return {
        "batch_size": bs,
        "repeats": len(batches),
        "model_only_ms": _summarize_timings(model_only_ms, bs),
        "end_to_end_ms": _summarize_timings(end_to_end_ms, bs),
    }


def _benchmark_ml_adapter(
    adapter: KNNAdapter | SVMAdapter | RFAdapter,
    extractor: HandcraftedFeatureExtractorAdapter,
    batches: list[list[np.ndarray]],
    warmup: int,
) -> dict[str, Any]:
    feat_ms: list[float] = []
    model_only_ms: list[float] = []
    end_to_end_ms: list[float] = []

    def _run_model(feats: np.ndarray) -> np.ndarray:
        if isinstance(adapter, SVMAdapter):
            return adapter.predict_proba_from_features(
                feats, apply_calibration=(adapter.calibrator is not None), allow_uncalibrated_softmax=(adapter.calibrator is None)
            )
        return adapter.predict_proba_from_features(feats, apply_calibration=(adapter.calibrator is not None))

    for w in range(min(warmup, len(batches))):
        f = extractor.extract_batch(batches[w])
        _ = _run_model(f)

    adapter.reset_counters()
    extractor.reset_counters()
    for patches in batches:
        t0 = time.perf_counter()
        feats = extractor.extract_batch(patches)
        t_feat = time.perf_counter()
        _ = _run_model(feats)
        t_end = time.perf_counter()
        feat_ms.append((t_feat - t0) * 1000.0)
        model_only_ms.append((t_end - t_feat) * 1000.0)
        end_to_end_ms.append((t_end - t0) * 1000.0)

    bs = len(batches[0])
    return {
        "batch_size": bs,
        "repeats": len(batches),
        "feature_extraction_ms": _summarize_timings(feat_ms, bs),
        "model_only_ms": _summarize_timings(model_only_ms, bs),
        "end_to_end_ms": _summarize_timings(end_to_end_ms, bs),
    }


def _benchmark_full_weighted_ensemble(
    ensemble: AdaptiveEnsemble,
    batches: list[list[np.ndarray]],
    warmup: int,
) -> dict[str, Any]:
    cnn = ensemble.cnn_adapter
    extractor = ensemble.feature_extractor
    active_sec = active_secondary_models(ensemble.weights, skip_zero_weight=ensemble.skip_zero_weight_models)
    weights = ensemble.weights

    def _run_once(patches: list[np.ndarray]) -> dict[str, float]:
        _sync_if_cuda(cnn.device)
        t0 = time.perf_counter()
        logits = cnn.predict_logits(patches)
        cnn_probs = cnn.predict_proba_from_logits(logits, apply_calibration=ensemble.use_calibration)
        _sync_if_cuda(cnn.device)
        t_cnn = time.perf_counter()

        sec_probs: dict[str, np.ndarray] = {}
        feats = np.empty((len(patches), 0), dtype=np.float32)
        if active_sec:
            feats = extractor.extract_batch(patches)
        t_feat = time.perf_counter()

        sec_times: dict[str, float] = {"knn": 0.0, "svm": 0.0, "rf": 0.0}
        for key in active_sec:
            ts = time.perf_counter()
            ad = ensemble.secondary_adapters[key]
            if isinstance(ad, SVMAdapter) or key == "svm":
                sec_probs[key] = ad.predict_proba_from_features(
                    feats,
                    apply_calibration=ensemble.use_calibration,
                    allow_uncalibrated_softmax=not ensemble.use_calibration,
                )
            else:
                sec_probs[key] = ad.predict_proba_from_features(feats, apply_calibration=ensemble.use_calibration)
            sec_times[key] = (time.perf_counter() - ts) * 1000.0

        t_fuse0 = time.perf_counter()
        _ = weighted_soft_voting({"cnn": cnn_probs, **sec_probs}, weights, num_classes=len(ensemble.class_names))
        t_end = time.perf_counter()

        return {
            "cnn_ms": (t_cnn - t0) * 1000.0,
            "feature_extraction_ms": (t_feat - t_cnn) * 1000.0,
            "knn_ms": sec_times["knn"],
            "svm_ms": sec_times["svm"],
            "rf_ms": sec_times["rf"],
            "fusion_ms": (t_end - t_fuse0) * 1000.0,
            "end_to_end_ms": (t_end - t0) * 1000.0,
            "model_only_ms": ((t_cnn - t0) * 1000.0) + sec_times["knn"] + sec_times["svm"] + sec_times["rf"] + ((t_end - t_fuse0) * 1000.0),
        }

    for w in range(min(warmup, len(batches))):
        _run_once(batches[w])

    ensemble.reset_counters()
    records = [_run_once(b) for b in batches]
    bs = len(batches[0])
    total_patches = bs * len(batches)
    return {
        "batch_size": bs,
        "repeats": len(batches),
        "early_exit_rate": 0.0,
        "fallback_rate": 1.0,
        "average_active_models": float(1.0 + len(active_sec)),
        "active_secondary_models": active_sec,
        "model_activation_counts": {
            "cnn": total_patches,
            **{k: (total_patches if k in active_sec else 0) for k in ("knn", "svm", "rf")},
        },
        "end_to_end_ms": _summarize_timings([r["end_to_end_ms"] for r in records], bs),
        "model_only_ms": _summarize_timings([r["model_only_ms"] for r in records], bs),
        "breakdown_mean_ms": {
            key: float(np.mean([r[key] for r in records]))
            for key in ("cnn_ms", "feature_extraction_ms", "knn_ms", "svm_ms", "rf_ms", "fusion_ms")
        },
    }


def _benchmark_adaptive_ensemble(
    ensemble: AdaptiveEnsemble,
    batches: list[list[np.ndarray]],
    warmup: int,
) -> dict[str, Any]:
    cnn = ensemble.cnn_adapter
    extractor = ensemble.feature_extractor
    active_sec = ensemble.active_secondary_keys
    weights = ensemble.weights

    def _run_once(patches: list[np.ndarray]) -> dict[str, Any]:
        _sync_if_cuda(cnn.device)
        t0 = time.perf_counter()
        logits = cnn.predict_logits(patches)
        cnn_probs = cnn.predict_proba_from_logits(logits, apply_calibration=ensemble.use_calibration)
        _sync_if_cuda(cnn.device)
        t_cnn = time.perf_counter()

        ee_mask = ensemble._compute_early_exit_mask(cnn_probs)
        final_probs = cnn_probs.copy()
        fb_idx = np.flatnonzero(~ee_mask)
        t_gate = time.perf_counter()

        feat_time = 0.0
        sec_times = {"knn": 0.0, "svm": 0.0, "rf": 0.0}
        fuse_time = 0.0

        if len(fb_idx) > 0 and active_sec:
            fb_patches = [patches[int(i)] for i in fb_idx]
            tf0 = time.perf_counter()
            feats = extractor.extract_batch(fb_patches)
            feat_time = (time.perf_counter() - tf0) * 1000.0

            sec_probs: dict[str, np.ndarray] = {}
            for key in active_sec:
                ts = time.perf_counter()
                ad = ensemble.secondary_adapters[key]
                if isinstance(ad, SVMAdapter) or key == "svm":
                    sec_probs[key] = ad.predict_proba_from_features(
                        feats,
                        apply_calibration=ensemble.use_calibration,
                        allow_uncalibrated_softmax=not ensemble.use_calibration,
                    )
                else:
                    sec_probs[key] = ad.predict_proba_from_features(feats, apply_calibration=ensemble.use_calibration)
                sec_times[key] = (time.perf_counter() - ts) * 1000.0

            tfu0 = time.perf_counter()
            final_probs[fb_idx] = weighted_soft_voting(
                {"cnn": cnn_probs[fb_idx], **sec_probs}, weights, num_classes=len(ensemble.class_names)
            )
            fuse_time = (time.perf_counter() - tfu0) * 1000.0

        t_end = time.perf_counter()
        cnn_ms = (t_cnn - t0) * 1000.0
        gate_ms = (t_gate - t_cnn) * 1000.0 + fuse_time
        return {
            "cnn_ms": cnn_ms,
            "feature_extraction_ms": feat_time,
            "knn_ms": sec_times["knn"],
            "svm_ms": sec_times["svm"],
            "rf_ms": sec_times["rf"],
            "gating_fusion_ms": gate_ms,
            "end_to_end_ms": (t_end - t0) * 1000.0,
            "model_only_ms": cnn_ms + sec_times["knn"] + sec_times["svm"] + sec_times["rf"] + gate_ms,
            "n_early_exit": int(np.sum(ee_mask)),
            "n_fallback": int(len(fb_idx)),
        }

    for w in range(min(warmup, len(batches))):
        _run_once(batches[w])

    ensemble.reset_counters()
    records = [_run_once(b) for b in batches]
    bs = len(batches[0])
    total_patches = bs * len(batches)
    total_ee = sum(r["n_early_exit"] for r in records)
    total_fb = sum(r["n_fallback"] for r in records)
    ee_rate = float(total_ee / max(1, total_patches))
    fb_rate = float(total_fb / max(1, total_patches))

    ee_branch_times = [r["end_to_end_ms"] for r in records if r["n_fallback"] == 0]
    fb_branch_times = [r["end_to_end_ms"] for r in records if r["n_fallback"] > 0]

    return {
        "batch_size": bs,
        "repeats": len(batches),
        "early_exit_rate": ee_rate,
        "fallback_rate": fb_rate,
        "average_active_models": float(1.0 + len(active_sec) * fb_rate),
        "model_activation_counts": {
            "cnn": total_patches,
            "feature_extractor_samples": int(ensemble.feature_extractor.sample_count),
            **{
                k: int(getattr(ensemble.secondary_adapters[k], "sample_count", 0))
                if k in ensemble.secondary_adapters
                else 0
                for k in ("knn", "svm", "rf")
            },
        },
        "end_to_end_ms": _summarize_timings([r["end_to_end_ms"] for r in records], bs),
        "model_only_ms": _summarize_timings([r["model_only_ms"] for r in records], bs),
        "early_exit_branch_ms": _summarize_timings(ee_branch_times, bs) if ee_branch_times else None,
        "fallback_branch_ms": _summarize_timings(fb_branch_times, bs) if fb_branch_times else None,
        "breakdown_mean_ms": {
            key: float(np.mean([r[key] for r in records]))
            for key in ("cnn_ms", "feature_extraction_ms", "knn_ms", "svm_ms", "rf_ms", "gating_fusion_ms")
        },
    }


def benchmark_multiple_configs(
    base_ensemble: AdaptiveEnsemble,
    named_configs: Mapping[str, AdaptiveEnsemble],
    patches_by_batch_size: Mapping[int, Sequence[np.ndarray]],
    warmup_by_bs: Mapping[int, int] | None = None,
    repeats_by_bs: Mapping[int, int] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Benchmark all 4 base models, Full Ensemble, and multiple Adaptive configs sharing adapters."""
    adapters = {
        "cnn": base_ensemble.cnn_adapter,
        "knn": base_ensemble.secondary_adapters.get("knn"),
        "svm": base_ensemble.secondary_adapters.get("svm"),
        "rf": base_ensemble.secondary_adapters.get("rf"),
    }
    checkpoint_load_seconds = {
        k: float(getattr(v, "checkpoint_load_seconds", 0.0))
        for k, v in adapters.items()
        if v is not None
    }

    results_by_bs: dict[str, Any] = {}
    for bs_int, patches in patches_by_batch_size.items():
        patch_list = [np.asarray(p, dtype=np.uint8) for p in patches]
        reps = int((repeats_by_bs or {}).get(bs_int, max(1, len(patch_list) // max(1, bs_int))))
        warmup = int((warmup_by_bs or {}).get(bs_int, 5))
        batches: list[list[np.ndarray]] = []
        cursor = 0
        for _ in range(reps):
            chunk = [patch_list[(cursor + j) % len(patch_list)] for j in range(bs_int)]
            cursor = (cursor + bs_int) % len(patch_list)
            batches.append(chunk)

        models_res: dict[str, Any] = {}
        models_res["base_cnn"] = _benchmark_single_cnn(base_ensemble.cnn_adapter, batches, warmup=warmup)
        if adapters["knn"] is not None:
            models_res["base_knn"] = _benchmark_ml_adapter(adapters["knn"], base_ensemble.feature_extractor, batches, warmup=warmup)
        if adapters["svm"] is not None:
            models_res["base_svm"] = _benchmark_ml_adapter(adapters["svm"], base_ensemble.feature_extractor, batches, warmup=warmup)
        if adapters["rf"] is not None:
            models_res["base_rf"] = _benchmark_ml_adapter(adapters["rf"], base_ensemble.feature_extractor, batches, warmup=warmup)

        models_res["ENS01_full_weighted_soft_voting"] = _benchmark_full_weighted_ensemble(base_ensemble, batches, warmup=warmup)
        full_e2e = models_res["ENS01_full_weighted_soft_voting"]["end_to_end_ms"]["mean"]

        for cfg_name, ens_obj in named_configs.items():
            res = _benchmark_adaptive_ensemble(ens_obj, batches, warmup=warmup)
            if full_e2e > 0:
                res["latency_reduction_pct_vs_full_ensemble"] = float(
                    ((full_e2e - res["end_to_end_ms"]["mean"]) / full_e2e) * 100.0
                )
            models_res[cfg_name] = res

        results_by_bs[f"batch_size_{bs_int}"] = models_res

    first_bs = next(iter(patches_by_batch_size.keys()))
    summary = {
        "runtime_environment": collect_runtime_environment(base_ensemble.cnn_adapter.device),
        "uses_prediction_cache": False,
        "checkpoint_load_seconds": checkpoint_load_seconds,
        "results_by_batch_size": results_by_bs,
        "models": results_by_bs[f"batch_size_{first_bs}"],
    }
    if output_path is not None:
        save_json_atomic(Path(output_path), summary)
    return summary


def run_ensemble_benchmark(
    ensemble: AdaptiveEnsemble,
    patches: Sequence[np.ndarray],
    batch_sizes: Sequence[int] = (1, 64),
    warmup: int = 5,
    max_repeats: int = 50,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run live end-to-end latency benchmark across all 4 base models, Full Ensemble, and Adaptive."""
    patch_list = [np.asarray(p, dtype=np.uint8) for p in patches]
    if not patch_list:
        raise ValueError("Benchmark requires at least one 64x64 RGB uint8 patch.")

    adapters = {
        "cnn": ensemble.cnn_adapter,
        "knn": ensemble.secondary_adapters.get("knn"),
        "svm": ensemble.secondary_adapters.get("svm"),
        "rf": ensemble.secondary_adapters.get("rf"),
    }
    checkpoint_load_seconds = {
        k: float(getattr(v, "checkpoint_load_seconds", 0.0))
        for k, v in adapters.items()
        if v is not None
    }

    per_batch_size: dict[str, Any] = {}
    for bs in batch_sizes:
        bs_int = int(bs)
        # Build deterministic cycling batches from real input patches without cache reuse
        batches: list[list[np.ndarray]] = []
        n_batches = min(int(max_repeats), max(5, len(patch_list) // max(1, bs_int)))
        cursor = 0
        for _ in range(n_batches):
            chunk = [patch_list[(cursor + j) % len(patch_list)] for j in range(bs_int)]
            cursor = (cursor + bs_int) % len(patch_list)
            batches.append(chunk)

        models_res: dict[str, Any] = {}
        models_res["msr_terrain_cnn"] = _benchmark_single_cnn(ensemble.cnn_adapter, batches, warmup=warmup)
        if adapters["knn"] is not None:
            models_res["knn"] = _benchmark_ml_adapter(adapters["knn"], ensemble.feature_extractor, batches, warmup=warmup)
        if adapters["svm"] is not None:
            models_res["svm"] = _benchmark_ml_adapter(adapters["svm"], ensemble.feature_extractor, batches, warmup=warmup)
        if adapters["rf"] is not None:
            models_res["random_forest"] = _benchmark_ml_adapter(adapters["rf"], ensemble.feature_extractor, batches, warmup=warmup)

        models_res["full_weighted_soft_voting"] = _benchmark_full_weighted_ensemble(ensemble, batches, warmup=warmup)
        models_res["adaptive_ensemble"] = _benchmark_adaptive_ensemble(ensemble, batches, warmup=warmup)

        full_e2e = models_res["full_weighted_soft_voting"]["end_to_end_ms"]["mean"]
        adap_e2e = models_res["adaptive_ensemble"]["end_to_end_ms"]["mean"]
        if full_e2e > 0:
            models_res["adaptive_ensemble"]["latency_reduction_pct_vs_full_ensemble"] = float(
                ((full_e2e - adap_e2e) / full_e2e) * 100.0
            )
        per_batch_size[f"batch_size_{bs_int}"] = models_res

    default_key = f"batch_size_{int(batch_sizes[0])}"
    summary = {
        "runtime_environment": collect_runtime_environment(ensemble.cnn_adapter.device),
        "n_unique_input_patches": len(patch_list),
        "uses_prediction_cache": False,
        "checkpoint_load_seconds": checkpoint_load_seconds,
        "ensemble_gating_mode": ensemble.gating_mode,
        "ensemble_global_threshold": ensemble.global_threshold,
        "ensemble_class_thresholds": ensemble.class_thresholds,
        "ensemble_weights": ensemble.weights,
        "results_by_batch_size": per_batch_size,
        "models": per_batch_size[default_key],
    }

    if output_path is not None:
        save_json_atomic(Path(output_path), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Adaptive Ensemble & Base Terrain Models.")
    parser.add_argument("--ensemble-config", required=True, help="Path to saved ensemble_config.json or run dir.")
    parser.add_argument("--manifest", default="data/rugd_hard_surface_data/manifest.csv", help="Manifest CSV path.")
    parser.add_argument("--dataset-root", default="data/rugd_hard_surface_data", help="Dataset root directory.")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="Split to sample real patches from.")
    parser.add_argument("--num-patches", type=int, default=256, help="Number of real RGB patches to preload.")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 64], help="Batch sizes to benchmark.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations.")
    parser.add_argument("--repeats", type=int, default=30, help="Timed repeats per batch size.")
    parser.add_argument("--device", default="auto", help="Device for CNN ('auto', 'cpu', 'cuda').")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    import pandas as pd
    from PIL import Image

    ensemble = AdaptiveEnsemble.load(args.ensemble_config, device=args.device, load_inactive=True)
    df = pd.read_csv(args.manifest, keep_default_na=False)
    sub = df[df["split"] == args.split].head(int(args.num_patches))
    root = Path(args.dataset_root)
    patches = []
    for rel in sub["patch_path"]:
        with Image.open(root / rel) as img:
            patches.append(np.asarray(img.convert("RGB"), dtype=np.uint8))

    res = run_ensemble_benchmark(
        ensemble=ensemble,
        patches=patches,
        batch_sizes=args.batch_sizes,
        warmup=args.warmup,
        max_repeats=args.repeats,
        output_path=args.output,
    )
    print(json.dumps(res["results_by_batch_size"], indent=2))


if __name__ == "__main__":
    main()
