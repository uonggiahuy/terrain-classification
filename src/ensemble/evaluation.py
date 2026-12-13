"""Complementarity analysis, ENS01-ENS04 evaluation, and diagnostic plotting.

Computes unified classification metrics, Hard Surface Patch-level IoU and false-alarm
error counts, Adaptive Early Exit / Net Error Reduction metrics, and real-data plots.

Import-safe: uses matplotlib Agg lazily inside plotting functions only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.models.cnn_utils import compute_classification_metrics

from .calibration import compute_binary_calibration, compute_ece
from .model_adapters import CANONICAL_CLASS_NAMES
from .threshold_optimizer import apply_class_dependent_threshold, apply_fixed_threshold
from .weighted_voting import active_secondary_models, weighted_soft_voting


def analyze_complementarity(
    y_true: Sequence[int],
    cnn_probs: np.ndarray,
    knn_probs: np.ndarray,
    svm_probs: np.ndarray,
    rf_probs: np.ndarray,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
) -> dict[str, Any]:
    """Quantify pairwise disagreement, Oracle accuracy, secondary error repair, and confidence."""
    y = np.asarray(y_true, dtype=np.int64)
    n = int(len(y))
    preds = {
        "cnn": np.argmax(cnn_probs, axis=1),
        "knn": np.argmax(knn_probs, axis=1),
        "svm": np.argmax(svm_probs, axis=1),
        "rf": np.argmax(rf_probs, axis=1),
    }
    correct = {k: (p == y) for k, p in preds.items()}
    model_keys = ("cnn", "knn", "svm", "rf")

    disagreement: dict[str, dict[str, float]] = {}
    for m1 in model_keys:
        disagreement[m1] = {
            m2: float(np.mean(preds[m1] != preds[m2])) if n > 0 else 0.0
            for m2 in model_keys
        }

    cnn_wrong = ~correct["cnn"]
    cnn_right = correct["cnn"]
    any_sec_right = correct["knn"] | correct["svm"] | correct["rf"]
    all_sec_wrong = (~correct["knn"]) & (~correct["svm"]) & (~correct["rf"])
    any_right = correct["cnn"] | any_sec_right
    all_wrong = ~any_right

    cnn_conf = np.max(cnn_probs, axis=1)

    def _conf_stats(mask: np.ndarray) -> dict[str, float | int]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"count": 0, "mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0}
        vals = cnn_conf[mask]
        return {
            "count": cnt,
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "p25": float(np.percentile(vals, 25)),
            "p75": float(np.percentile(vals, 75)),
        }

    gravel_to_hs_info: dict[str, Any] = {}
    if "gravel" in class_names and "hard_surface" in class_names:
        gravel_id = list(class_names).index("gravel")
        hs_id = list(class_names).index("hard_surface")
        g2hs_mask = (y == gravel_id) & (preds["cnn"] == hs_id)
        g2hs_count = int(np.sum(g2hs_mask))
        gravel_to_hs_info = {
            "cnn_gravel_to_hard_surface_count": g2hs_count,
            "repaired_by_rf": int(np.sum(g2hs_mask & correct["rf"])),
            "repaired_by_svm": int(np.sum(g2hs_mask & correct["svm"])),
            "repaired_by_knn": int(np.sum(g2hs_mask & correct["knn"])),
            "repaired_by_any_secondary": int(np.sum(g2hs_mask & any_sec_right)),
            "all_secondary_also_wrong": int(np.sum(g2hs_mask & all_sec_wrong)),
            "cnn_confidence_on_gravel_to_hs": _conf_stats(g2hs_mask),
        }

    return {
        "n_samples": n,
        "standalone_accuracy": {k: float(np.mean(correct[k])) if n > 0 else 0.0 for k in model_keys},
        "pairwise_disagreement": disagreement,
        "cnn_wrong_total": int(np.sum(cnn_wrong)),
        "cnn_wrong_rf_right": int(np.sum(cnn_wrong & correct["rf"])),
        "cnn_wrong_svm_right": int(np.sum(cnn_wrong & correct["svm"])),
        "cnn_wrong_knn_right": int(np.sum(cnn_wrong & correct["knn"])),
        "cnn_wrong_any_secondary_right": int(np.sum(cnn_wrong & any_sec_right)),
        "cnn_right_all_secondary_wrong": int(np.sum(cnn_right & all_sec_wrong)),
        "cnn_right_any_secondary_wrong": int(np.sum(cnn_right & (~correct["knn"] | ~correct["svm"] | ~correct["rf"]))),
        "all_models_wrong_count": int(np.sum(all_wrong)),
        "all_models_wrong_rate": float(np.mean(all_wrong)) if n > 0 else 0.0,
        "oracle_accuracy": float(np.mean(any_right)) if n > 0 else 0.0,
        "cnn_confidence_correct": _conf_stats(cnn_right),
        "cnn_confidence_incorrect": _conf_stats(cnn_wrong),
        "gravel_to_hard_surface_analysis": gravel_to_hs_info,
    }


def evaluate_ensemble_predictions(
    y_true: Sequence[int],
    final_probs: np.ndarray,
    cnn_probs: np.ndarray,
    early_exit_mask: np.ndarray,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    active_secondary_count: int = 3,
    is_standalone: bool = False,
) -> dict[str, Any]:
    """Compute unified classification, Hard Surface (patch-level IoU), and adaptive metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    final_pred = np.argmax(final_probs, axis=1)
    cnn_pred = np.argmax(cnn_probs, axis=1)
    ee = np.asarray(early_exit_mask, dtype=bool)
    fb = ~ee

    base_metrics = compute_classification_metrics(y, final_pred, class_names=class_names)

    n = max(1, len(y))
    n_ee = int(np.sum(ee))
    n_fb = int(np.sum(fb))
    ee_rate = float(n_ee / n)
    fb_rate = float(n_fb / n)
    avg_active = 1.0 if is_standalone else float(1.0 + float(active_secondary_count) * fb_rate)

    ee_by_pred_class: dict[str, float] = {}
    for cid, cname in enumerate(class_names):
        mask_cls = cnn_pred == cid
        cnt = int(np.sum(mask_cls))
        ee_by_pred_class[str(cname)] = float(np.mean(ee[mask_cls])) if cnt > 0 else 0.0

    cnn_correct = cnn_pred == y
    final_correct = final_pred == y
    fixed = int(np.sum((~cnn_correct) & final_correct))
    broken = int(np.sum(cnn_correct & (~final_correct)))

    adaptive_metrics = {
        "n_samples": int(len(y)),
        "early_exit_count": n_ee,
        "fallback_count": n_fb,
        "early_exit_rate": ee_rate,
        "fallback_rate": fb_rate,
        "early_exit_rate_by_cnn_predicted_class": ee_by_pred_class,
        "average_active_models": avg_active,
        "early_exit_accuracy": float(np.mean(final_correct[ee])) if n_ee > 0 else None,
        "fallback_accuracy_before_fusion": float(np.mean(cnn_correct[fb])) if n_fb > 0 else None,
        "fallback_accuracy_after_fusion": float(np.mean(final_correct[fb])) if n_fb > 0 else None,
        "cnn_errors_fixed": fixed,
        "cnn_correct_broken": broken,
        "net_error_reduction": int(fixed - broken),
    }

    return {
        **base_metrics,
        "adaptive": adaptive_metrics,
    }


def run_ens01_to_ens04(
    y_true: Sequence[int],
    calibrated_probs: Mapping[str, np.ndarray],
    uncalibrated_probs: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    fixed_threshold: float,
    class_thresholds: Mapping[str, float],
    ens04_mode: str = "fixed",
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    skip_zero_weight_models: bool = True,
) -> dict[str, Any]:
    """Run controlled comparison across 4 base models and ENS01-ENS04 on identical samples.

    - ENS01: Full Weighted Soft Voting (calibrated, always fallback)
    - ENS02: Adaptive Ensemble with Fixed Threshold (same calibration + weights as ENS01)
    - ENS03: Adaptive Ensemble with Class-dependent Threshold (same calibration + weights as ENS01)
    - ENS04: Adaptive Ensemble WITHOUT Calibration (same weights + thresholds as corresponding calibrated ENS02/03)
    """
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    sec_count = len(active_secondary_models(weights, skip_zero_weight=skip_zero_weight_models))

    results: dict[str, Any] = {}
    # Standalone baselines (always evaluated on raw model outputs with 1.0 active model)
    for name in ("knn", "svm", "rf", "cnn"):
        p_eval = uncalibrated_probs[name] if name in uncalibrated_probs else calibrated_probs[name]
        ee_mask = np.ones((n,), dtype=bool) if name == "cnn" else np.zeros((n,), dtype=bool)
        results[f"base_{name}"] = evaluate_ensemble_predictions(
            y,
            p_eval,
            calibrated_probs["cnn"],
            ee_mask,
            class_names=class_names,
            active_secondary_count=0,
            is_standalone=True,
        )

    # ENS01: Full Weighted Soft Voting (calibrated)
    fused_cal = weighted_soft_voting(calibrated_probs, weights, num_classes=len(class_names))
    results["ENS01_full_weighted_soft_voting"] = evaluate_ensemble_predictions(
        y,
        fused_cal,
        calibrated_probs["cnn"],
        np.zeros((n,), dtype=bool),
        class_names=class_names,
        active_secondary_count=sec_count,
    )

    # ENS02: Adaptive Fixed Threshold (calibrated, same weights)
    ens02_probs, ens02_ee = apply_fixed_threshold(calibrated_probs["cnn"], fused_cal, fixed_threshold)
    results["ENS02_adaptive_fixed"] = evaluate_ensemble_predictions(
        y,
        ens02_probs,
        calibrated_probs["cnn"],
        ens02_ee,
        class_names=class_names,
        active_secondary_count=sec_count,
    )

    # ENS03: Adaptive Class-dependent Threshold (calibrated, same weights)
    ens03_probs, ens03_ee = apply_class_dependent_threshold(
        calibrated_probs["cnn"], fused_cal, class_thresholds, class_names=class_names
    )
    results["ENS03_adaptive_class_dependent"] = evaluate_ensemble_predictions(
        y,
        ens03_probs,
        calibrated_probs["cnn"],
        ens03_ee,
        class_names=class_names,
        active_secondary_count=sec_count,
    )

    # ENS04: Adaptive without Calibration (same weights and matching threshold(s))
    fused_uncal = weighted_soft_voting(uncalibrated_probs, weights, num_classes=len(class_names))
    if ens04_mode == "class_dependent":
        ens04_probs, ens04_ee = apply_class_dependent_threshold(
            uncalibrated_probs["cnn"], fused_uncal, class_thresholds, class_names=class_names
        )
    else:
        ens04_probs, ens04_ee = apply_fixed_threshold(
            uncalibrated_probs["cnn"], fused_uncal, fixed_threshold
        )
    results["ENS04_adaptive_no_calibration"] = evaluate_ensemble_predictions(
        y,
        ens04_probs,
        uncalibrated_probs["cnn"],
        ens04_ee,
        class_names=class_names,
        active_secondary_count=sec_count,
    )
    results["ENS04_adaptive_no_calibration"]["compared_against_mode"] = ens04_mode

    return results


def _get_pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def generate_ensemble_plots(
    figures_dir: str | Path,
    ens_comparison: Mapping[str, Mapping[str, Any]],
    calibration_report: Mapping[str, Any] | None = None,
    y_true: Sequence[int] | None = None,
    cnn_probs_cal: np.ndarray | None = None,
    fixed_sweep: Mapping[str, Any] | None = None,
    benchmark_summary: Mapping[str, Any] | None = None,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
) -> list[Path]:
    """Generate all real-data evaluation, calibration, threshold, and latency figures."""
    plt = _get_pyplot()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Accuracy & Macro-F1 comparison
    names = list(ens_comparison.keys())
    accs = [float(ens_comparison[k]["accuracy"]) * 100.0 for k in names]
    f1s = [float(ens_comparison[k]["macro_f1"]) * 100.0 for k in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 0.18, accs, width=0.36, label="Accuracy (%)")
    ax.bar(x + 0.18, f1s, width=0.36, label="Macro-F1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model & Ensemble Comparison (Accuracy & Macro-F1)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p1 = out_dir / "model_comparison_accuracy_macro_f1.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Per-class F1-score comparison
    fig, ax = plt.subplots(figsize=(12, 5))
    width = 0.8 / max(1, len(names))
    for i, mname in enumerate(names):
        vals = [float(ens_comparison[mname]["per_class"][c]["f1"]) * 100.0 for c in class_names]
        ax.bar(np.arange(len(class_names)) + (i - len(names) / 2.0 + 0.5) * width, vals, width=width, label=mname)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_ylabel("F1-score (%)")
    ax.set_title("Per-Class F1-Score Comparison")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    p2 = out_dir / "per_class_f1_comparison.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Confusion Matrix of Ensemble experiments
    ens_keys = [k for k in names if k.startswith("ENS")]
    if ens_keys:
        ncols = min(4, len(ens_keys))
        nrows = int(np.ceil(len(ens_keys) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.8 * nrows), squeeze=False)
        for ax in axes.flat:
            ax.set_visible(False)
        im = None
        for idx_ek, ek in enumerate(ens_keys):
            ax = axes.flat[idx_ek]
            ax.set_visible(True)
            cm = np.asarray(ens_comparison[ek]["normalized_confusion_matrix"], dtype=np.float64)
            im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0)
            ax.set_title(ek, fontsize=8)
            ax.set_xticks(range(len(class_names)))
            ax.set_yticks(range(len(class_names)))
            ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=7)
            ax.set_yticklabels(class_names, fontsize=7)
            for r in range(cm.shape[0]):
                for c in range(cm.shape[1]):
                    ax.text(c, r, f"{cm[r, c]:.2f}", ha="center", va="center", fontsize=7)
        fig.subplots_adjust(left=0.07, right=0.92, top=0.90, bottom=0.14, wspace=0.32, hspace=0.38)
        if im is not None:
            cax = fig.add_axes([0.94, 0.16, 0.015, 0.72])
            fig.colorbar(im, cax=cax)
        p3 = out_dir / "ensemble_confusion_matrices.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved_paths.append(p3)

        # 4a. Error Correction Analysis
        fig, ax = plt.subplots(figsize=(10, 4.5))
        fixed_vals = [ens_comparison[k]["adaptive"]["cnn_errors_fixed"] for k in ens_keys]
        broken_vals = [ens_comparison[k]["adaptive"]["cnn_correct_broken"] for k in ens_keys]
        xk = np.arange(len(ens_keys))
        ax.bar(xk - 0.18, fixed_vals, width=0.36, label="CNN Errors Corrected", color="seagreen")
        ax.bar(xk + 0.18, broken_vals, width=0.36, label="CNN Correct Broken", color="indianred")
        ax.set_xticks(xk)
        ax.set_xticklabels(ens_keys, rotation=24, ha="right", fontsize=8)
        ax.set_ylabel("Sample Count")
        ax.set_title("Error Correction Analysis vs MSR-TerrainCNN")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        p4a = out_dir / "error_correction_analysis.png"
        fig.tight_layout()
        fig.savefig(p4a, dpi=150)
        plt.close(fig)
        saved_paths.append(p4a)

        # 4b. Model Activation Rate
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ee_rates = [ens_comparison[k]["adaptive"]["early_exit_rate"] * 100.0 for k in ens_keys]
        fb_rates = [ens_comparison[k]["adaptive"]["fallback_rate"] * 100.0 for k in ens_keys]
        ax.bar(xk, ee_rates, label="Early Exit (CNN only %)", color="steelblue")
        ax.bar(xk, fb_rates, bottom=ee_rates, label="Fallback (All Active %)", color="darkorange")
        ax.set_xticks(xk)
        ax.set_xticklabels(ens_keys, rotation=24, ha="right", fontsize=8)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Model Activation Rate by Experiment")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        p4b = out_dir / "model_activation_rate.png"
        fig.tight_layout()
        fig.savefig(p4b, dpi=150)
        plt.close(fig)
        saved_paths.append(p4b)

    # 5. Reliability Diagrams before vs after calibration
    if calibration_report:
        models_with_cal = [m for m in ("cnn", "svm", "rf", "knn") if m in calibration_report]
        if models_with_cal:
            fig, axes = plt.subplots(1, len(models_with_cal), figsize=(4.2 * len(models_with_cal), 4))
            if len(models_with_cal) == 1:
                axes = [axes]
            for ax, m in zip(axes, models_with_cal):
                entry = calibration_report[m]
                before_key = "before" if "before" in entry else (
                    "before_uncalibrated_softmax" if "before_uncalibrated_softmax" in entry else "before_native"
                )
                for label, key, style in (
                    (f"Before (ECE={entry[before_key]['ece']:.4f})", before_key, "--o"),
                    (f"After (ECE={entry['after']['ece']:.4f})", "after", "-s"),
                ):
                    bins = [b for b in entry[key]["reliability_diagram"]["bins"] if b["count"] > 0]
                    if bins:
                        confs = [b["avg_confidence"] for b in bins]
                        accs_b = [b["avg_accuracy"] for b in bins]
                        ax.plot(confs, accs_b, style, markersize=4, label=label)
                ax.plot([0, 1], [0, 1], "k:", alpha=0.6)
                ax.set_title(f"{m.upper()} ({entry.get('selected_method', '')})", fontsize=9)
                ax.set_xlabel("Confidence")
                ax.set_ylabel("Accuracy")
                ax.legend(fontsize=7)
                ax.grid(alpha=0.3)
            p5 = out_dir / "reliability_diagrams_before_after.png"
            fig.tight_layout()
            fig.savefig(p5, dpi=150)
            plt.close(fig)
            saved_paths.append(p5)

    # 6. Confidence Distribution for CNN correct vs incorrect predictions
    if y_true is not None and cnn_probs_cal is not None:
        y_arr = np.asarray(y_true, dtype=np.int64)
        pred_cnn = np.argmax(cnn_probs_cal, axis=1)
        conf_cnn = np.max(cnn_probs_cal, axis=1)
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        bins = np.linspace(0.25, 1.0, 26)
        ax.hist(conf_cnn[pred_cnn == y_arr], bins=bins, alpha=0.65, density=True, label="CNN Correct")
        ax.hist(conf_cnn[pred_cnn != y_arr], bins=bins, alpha=0.65, density=True, label="CNN Incorrect")
        ax.set_xlabel("Calibrated CNN Confidence")
        ax.set_ylabel("Density")
        ax.set_title("CNN Confidence Distribution (Correct vs Incorrect)")
        ax.legend()
        ax.grid(alpha=0.3)
        p6 = out_dir / "cnn_confidence_histogram.png"
        fig.tight_layout()
        fig.savefig(p6, dpi=150)
        plt.close(fig)
        saved_paths.append(p6)

    # 7. Individual Threshold Curves + Inference Cost + Pareto Frontier
    if fixed_sweep and fixed_sweep.get("sweep"):
        rows = fixed_sweep["sweep"]
        taus = [r["threshold"] for r in rows]

        def _save_curve(fname: str, yvals, title: str, ylabel: str, xlabel: str = "Confidence Threshold tau", label: str | None = None, yvals2=None, label2: str | None = None) -> None:
            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            ax.plot(taus, yvals, "-o", markersize=3, label=label)
            if yvals2 is not None:
                ax.plot(taus, yvals2, "-s", markersize=3, label=label2)
                ax.legend()
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            out_p = out_dir / fname
            fig.tight_layout()
            fig.savefig(out_p, dpi=150)
            plt.close(fig)
            saved_paths.append(out_p)

        _save_curve("threshold_vs_macro_f1.png", [r["macro_f1"] * 100.0 for r in rows], "Threshold vs Macro-F1", "Macro-F1 (%)")
        _save_curve("threshold_vs_early_exit_rate.png", [r["early_exit_rate"] * 100.0 for r in rows], "Threshold vs Early Exit Rate", "Early Exit Rate (%)")
        _save_curve(
            "threshold_vs_hard_surface_precision_recall.png",
            [r["hard_surface_precision"] * 100.0 for r in rows],
            "Threshold vs Hard Surface Precision & Recall",
            "Score (%)",
            label="Hard Surface Precision",
            yvals2=[r["hard_surface_recall"] * 100.0 for r in rows],
            label2="Hard Surface Recall",
        )

        # Macro-F1 vs Estimated Relative Compute Cost
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.scatter(
            [r["estimated_relative_compute_cost"] * 100.0 for r in rows],
            [r["macro_f1"] * 100.0 for r in rows],
            alpha=0.75,
        )
        ax.set_xlabel("Estimated Relative Secondary Compute Cost (%)")
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("Macro-F1 vs Estimated Inference Cost")
        ax.grid(alpha=0.3)
        p_cost = out_dir / "macro_f1_vs_inference_cost.png"
        fig.tight_layout()
        fig.savefig(p_cost, dpi=150)
        plt.close(fig)
        saved_paths.append(p_cost)

        # Pareto Frontier (Early Exit Rate vs Macro-F1)
        pareto = fixed_sweep.get("pareto_frontier", [])
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        ax.scatter(
            [r["early_exit_rate"] * 100.0 for r in rows],
            [r["macro_f1"] * 100.0 for r in rows],
            alpha=0.55,
            label="Fixed Threshold Sweep",
        )
        if pareto:
            ax.plot(
                [r["early_exit_rate"] * 100.0 for r in pareto],
                [r["macro_f1"] * 100.0 for r in pareto],
                "-r",
                linewidth=2,
                label="Pareto Frontier",
            )
        ax.set_xlabel("Early Exit Rate (%)")
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("Pareto Frontier: Early Exit Rate vs Macro-F1")
        ax.legend()
        ax.grid(alpha=0.3)
        p_par = out_dir / "pareto_frontier.png"
        fig.tight_layout()
        fig.savefig(p_par, dpi=150)
        plt.close(fig)
        saved_paths.append(p_par)

    # 8. Real Latency Comparison & Macro-F1 vs Latency
    if benchmark_summary and benchmark_summary.get("models"):
        lat_map = benchmark_summary["models"]
        # Latency bar comparison (bs=1 or default batch size)
        bnames = list(lat_map.keys())
        means = [float(lat_map[k]["end_to_end_ms"]["mean"]) for k in bnames]
        p95s = [float(lat_map[k]["end_to_end_ms"]["p95"]) for k in bnames]
        xb = np.arange(len(bnames))
        fig, ax = plt.subplots(figsize=(11, 4.6))
        ax.bar(xb - 0.18, means, width=0.36, label="Mean E2E Latency (ms)")
        ax.bar(xb + 0.18, p95s, width=0.36, label="P95 E2E Latency (ms)")
        ax.set_xticks(xb)
        ax.set_xticklabels(bnames, rotation=24, ha="right", fontsize=8)
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"End-to-End Inference Latency Comparison (batch_size={lat_map[bnames[0]]['batch_size']})")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        p_lat = out_dir / "latency_comparison.png"
        fig.tight_layout()
        fig.savefig(p_lat, dpi=150)
        plt.close(fig)
        saved_paths.append(p_lat)

        # Macro-F1 vs Real Latency scatter
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        key_mapping = {
            "knn": "base_knn",
            "svm": "base_svm",
            "random_forest": "base_rf",
            "msr_terrain_cnn": "base_cnn",
            "full_weighted_soft_voting": "ENS01_full_weighted_soft_voting",
            "adaptive_ensemble": "ENS02_adaptive_fixed",
        }
        for bkey, ckey in key_mapping.items():
            if bkey in lat_map and ckey in ens_comparison:
                lat = float(lat_map[bkey]["end_to_end_ms"]["mean"])
                f1_val = float(ens_comparison[ckey]["macro_f1"]) * 100.0
                ax.scatter([lat], [f1_val], s=85, label=f"{bkey} ({lat:.2f}ms, {f1_val:.2f}%)")
        for bkey in bnames:
            if bkey in ens_comparison and bkey not in key_mapping:
                lat = float(lat_map[bkey]["end_to_end_ms"]["mean"])
                f1_val = float(ens_comparison[bkey]["macro_f1"]) * 100.0
                ax.scatter([lat], [f1_val], s=85, label=f"{bkey} ({lat:.2f}ms, {f1_val:.2f}%)")
        ax.set_xlabel("End-to-End Mean Latency (ms / batch)")
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("Macro-F1 vs Real Inference Latency")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        p8 = out_dir / "macro_f1_vs_latency.png"
        fig.tight_layout()
        fig.savefig(p8, dpi=150)
        plt.close(fig)
        saved_paths.append(p8)

    return saved_paths
