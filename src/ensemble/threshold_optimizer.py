"""Fixed and Class-dependent Confidence Threshold optimization and Pareto analysis.

All gating decisions use CNN predicted probability ONLY (never ground truth).
Threshold inequality uses `confidence >= tau` for Early Exit.

Import-safe: no model loading or data reading on import.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from src.models.cnn_utils import compute_hard_surface_and_error_metrics

from .model_adapters import CANONICAL_CLASS_NAMES


def apply_fixed_threshold(
    cnn_probs: np.ndarray,
    fused_probs: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(final_probs, early_exit_mask)` where `max(cnn_probs) >= tau` exits early."""
    cnn_conf = np.max(cnn_probs, axis=1)
    early_exit_mask = cnn_conf >= float(tau)
    final_probs = np.where(early_exit_mask[:, None], cnn_probs, fused_probs)
    return final_probs, early_exit_mask


def apply_class_dependent_threshold(
    cnn_probs: np.ndarray,
    fused_probs: np.ndarray,
    thresholds_by_class: Mapping[str, float] | Sequence[float],
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Gate samples using CNN predicted class ONLY (`argmax(cnn_probs)` >= tau[pred_cls])."""
    if isinstance(thresholds_by_class, Mapping):
        thr_vec = np.array([float(thresholds_by_class[c]) for c in class_names], dtype=np.float64)
    else:
        thr_vec = np.asarray(thresholds_by_class, dtype=np.float64)
        if thr_vec.shape != (len(class_names),):
            raise ValueError(f"Expected {len(class_names)} class thresholds, got {thr_vec.shape}")

    cnn_pred = np.argmax(cnn_probs, axis=1)
    cnn_conf = np.max(cnn_probs, axis=1)
    sample_thresholds = thr_vec[cnn_pred]
    early_exit_mask = cnn_conf >= sample_thresholds
    final_probs = np.where(early_exit_mask[:, None], cnn_probs, fused_probs)
    return final_probs, early_exit_mask


def evaluate_gating_outcome(
    cnn_probs: np.ndarray,
    final_probs: np.ndarray,
    early_exit_mask: np.ndarray,
    y_true: Sequence[int],
    active_secondary_count: int = 3,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
) -> dict[str, Any]:
    """Compute classification, Hard Surface, and gating-cost metrics for one threshold setting."""
    y = np.asarray(y_true, dtype=np.int64)
    y_pred = np.argmax(final_probs, axis=1)
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y, y_pred))
    bal_acc = float(balanced_accuracy_score(y, y_pred))
    macro_f1 = float(f1_score(y, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y, y_pred, labels=labels)
    hs_metrics, critical = compute_hard_surface_and_error_metrics(cm, class_names)
    hs = hs_metrics or {"precision": 0.0, "recall": 0.0, "f1": 0.0, "patch_level_iou": 0.0}

    n = max(1, len(y))
    ee_rate = float(np.sum(early_exit_mask) / n)
    fb_rate = float(1.0 - ee_rate)
    avg_active_models = float(1.0 + float(active_secondary_count) * fb_rate)
    # Estimated relative secondary workload (0% at always-early-exit, 100% at always-fallback)
    est_rel_cost = float((1.0 + active_secondary_count * fb_rate) / (1.0 + active_secondary_count))

    return {
        "macro_f1": macro_f1,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "hard_surface_precision": float(hs["precision"]),
        "hard_surface_recall": float(hs["recall"]),
        "hard_surface_f1": float(hs["f1"]),
        "hard_surface_iou": float(hs["patch_level_iou"]),
        "gravel_to_hard_surface": int(critical["gravel_to_hard_surface"]),
        "total_false_hard_surface": int(critical["total_false_hard_surface"]),
        "early_exit_rate": ee_rate,
        "fallback_rate": fb_rate,
        "average_active_models": avg_active_models,
        "estimated_relative_compute_cost": est_rel_cost,
    }


def compute_pareto_frontier(
    records: Sequence[Mapping[str, Any]],
    quality_key: str = "macro_f1",
    efficiency_key: str = "early_exit_rate",
) -> list[dict[str, Any]]:
    """Extract non-dominated Pareto frontier maximizing both quality and efficiency."""
    if not records:
        return []
    ordered = sorted(
        (dict(r) for r in records),
        key=lambda r: (float(r[efficiency_key]), float(r[quality_key])),
        reverse=True,
    )
    frontier: list[dict[str, Any]] = []
    best_quality = -float("inf")
    for row in ordered:
        q = float(row[quality_key])
        if q >= best_quality - 1e-12:
            if not frontier or float(frontier[-1][efficiency_key]) > float(row[efficiency_key]) + 1e-12 or q > best_quality + 1e-12:
                frontier.append(row)
                best_quality = max(best_quality, q)
    frontier.sort(key=lambda r: float(r[efficiency_key]))
    return frontier


def select_operating_points(
    records: Sequence[Mapping[str, Any]],
    full_ensemble_macro_f1: float,
    balanced_drop: float = 0.0025,
    efficiency_drop: float = 0.0050,
    min_early_exit_for_balanced: float = 0.0,
) -> dict[str, dict[str, Any] | None]:
    """Select Accuracy-oriented, Balanced (<=0.25pp drop), and Efficiency-oriented (<=0.50pp drop)."""
    if not records:
        return {"accuracy_oriented": None, "balanced": None, "efficiency_oriented": None}

    acc_oriented = dict(
        max(
            records,
            key=lambda r: (
                round(float(r["macro_f1"]), 8),
                float(r["hard_surface_precision"]),
                float(r["early_exit_rate"]),
            ),
        )
    )

    bal_pool = [
        r
        for r in records
        if (float(full_ensemble_macro_f1) - float(r["macro_f1"])) <= float(balanced_drop)
        and float(r["early_exit_rate"]) >= float(min_early_exit_for_balanced)
    ]
    if not bal_pool:
        bal_pool = [
            r
            for r in records
            if (float(acc_oriented["macro_f1"]) - float(r["macro_f1"])) <= float(balanced_drop)
        ] or list(records)
    balanced = dict(
        max(
            bal_pool,
            key=lambda r: (
                float(r["early_exit_rate"]),
                float(r["macro_f1"]),
                float(r["hard_surface_precision"]),
            ),
        )
    )

    eff_pool = [
        r
        for r in records
        if (float(full_ensemble_macro_f1) - float(r["macro_f1"])) <= float(efficiency_drop)
    ]
    if not eff_pool:
        eff_pool = [
            r
            for r in records
            if (float(acc_oriented["macro_f1"]) - float(r["macro_f1"])) <= float(efficiency_drop)
        ] or list(records)
    eff_oriented = dict(
        max(
            eff_pool,
            key=lambda r: (
                float(r["early_exit_rate"]),
                float(r["macro_f1"]),
                float(r["hard_surface_precision"]),
            ),
        )
    )

    return {
        "accuracy_oriented": acc_oriented,
        "balanced": balanced,
        "efficiency_oriented": eff_oriented,
    }


def sweep_fixed_thresholds(
    cnn_probs: np.ndarray,
    fused_probs: np.ndarray,
    y_true: Sequence[int],
    taus: Sequence[float] | None = None,
    active_secondary_count: int = 3,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
) -> dict[str, Any]:
    """Sweep global confidence threshold `tau` in [0.50, 0.99] + boundary baselines."""
    if taus is None:
        sweep_vals = [round(0.50 + 0.01 * i, 2) for i in range(50)]
    else:
        sweep_vals = [float(t) for t in taus]

    # Boundary configurations: Always Early Exit (tau=0.0) and Always Fallback (tau=1.01)
    always_ee_probs, always_ee_mask = apply_fixed_threshold(cnn_probs, fused_probs, tau=0.0)
    always_ee_metrics = {
        "label": "always_early_exit",
        "threshold": 0.0,
        **evaluate_gating_outcome(
            cnn_probs, always_ee_probs, always_ee_mask, y_true, active_secondary_count, class_names
        ),
    }

    always_fb_probs, always_fb_mask = apply_fixed_threshold(cnn_probs, fused_probs, tau=1.01)
    always_fb_metrics = {
        "label": "always_fallback",
        "threshold": 1.01,
        **evaluate_gating_outcome(
            cnn_probs, always_fb_probs, always_fb_mask, y_true, active_secondary_count, class_names
        ),
    }

    records: list[dict[str, Any]] = []
    for tau in sweep_vals:
        final_p, ee_mask = apply_fixed_threshold(cnn_probs, fused_probs, tau=tau)
        row = {
            "threshold": float(tau),
            **evaluate_gating_outcome(
                cnn_probs, final_p, ee_mask, y_true, active_secondary_count, class_names
            ),
        }
        records.append(row)

    pareto = compute_pareto_frontier([always_ee_metrics, *records, always_fb_metrics])
    ops = select_operating_points(records, full_ensemble_macro_f1=always_fb_metrics["macro_f1"])

    return {
        "always_early_exit": always_ee_metrics,
        "always_fallback": always_fb_metrics,
        "sweep": records,
        "pareto_frontier": pareto,
        "operating_points": ops,
    }


def optimize_class_dependent_thresholds(
    cnn_probs: np.ndarray,
    fused_probs: np.ndarray,
    y_true: Sequence[int],
    init_thresholds: Mapping[str, float] | None = None,
    candidate_grid: Sequence[float] | None = None,
    max_rounds: int = 4,
    active_secondary_count: int = 3,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    seed_fixed_threshold: float | None = None,
) -> dict[str, Any]:
    """Optimize per-predicted-class thresholds via coordinate search + Hard Surface sensitivity."""
    default_init = {"grass": 0.85, "gravel": 0.90, "hard_surface": 0.95, "mulch": 0.85}
    base_init = (
        {str(c): float(init_thresholds[c]) for c in class_names}
        if init_thresholds is not None
        else {str(c): float(default_init.get(c, 0.90)) for c in class_names}
    )
    if candidate_grid is None:
        grid = sorted(
            set([round(0.50 + 0.05 * i, 2) for i in range(10)] + [0.88, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99])
        )
    else:
        grid = sorted(set(float(v) for v in candidate_grid))

    full_probs, full_mask = apply_fixed_threshold(cnn_probs, fused_probs, tau=1.01)
    full_metrics = evaluate_gating_outcome(
        cnn_probs, full_probs, full_mask, y_true, active_secondary_count, class_names
    )

    visited: dict[tuple[float, ...], dict[str, Any]] = {}

    def _eval_vec(thr_dict: Mapping[str, float]) -> dict[str, Any]:
        key = tuple(round(float(thr_dict[c]), 4) for c in class_names)
        if key in visited:
            return visited[key]
        final_p, ee_mask = apply_class_dependent_threshold(
            cnn_probs, fused_probs, thr_dict, class_names=class_names
        )
        m = evaluate_gating_outcome(
            cnn_probs, final_p, ee_mask, y_true, active_secondary_count, class_names
        )
        rec = {"thresholds": {str(c): float(thr_dict[c]) for c in class_names}, **m}
        visited[key] = rec
        return rec

    starts: list[dict[str, float]] = [dict(base_init)]
    if seed_fixed_threshold is not None:
        starts.append({str(c): float(seed_fixed_threshold) for c in class_names})

    # Objective modes during multi-start coordinate search:
    # (a) pure macro_f1 (with HS precision + early exit tiebreak)
    # (b) balanced: penalize macro_f1 drops beyond 0.25pp vs full ensemble, reward early_exit_rate
    # (c) efficiency: penalize macro_f1 drops beyond 0.50pp vs full ensemble, reward early_exit_rate
    def _coordinate_search(start_dict: dict[str, float], score_fn: Any) -> dict[str, Any]:
        cur = dict(start_dict)
        best_rec = _eval_vec(cur)
        best_score = score_fn(best_rec)
        for _ in range(int(max_rounds)):
            improved = False
            for cls_name in class_names:
                orig_val = cur[str(cls_name)]
                for val in grid:
                    cur[str(cls_name)] = float(val)
                    rec = _eval_vec(cur)
                    sc = score_fn(rec)
                    if sc > best_score and any(abs(a - b) > 1e-9 for a, b in zip(sc, best_score)):
                        best_score = sc
                        best_rec = rec
                        orig_val = float(val)
                        improved = True
                cur[str(cls_name)] = orig_val
            if not improved:
                break
        return best_rec

    full_f1 = float(full_metrics["macro_f1"])

    for s in starts:
        _coordinate_search(
            s,
            lambda r: (float(r["macro_f1"]), float(r["hard_surface_precision"]), float(r["early_exit_rate"])),
        )
        _coordinate_search(
            s,
            lambda r: (
                float(r["early_exit_rate"]) if (full_f1 - float(r["macro_f1"])) <= 0.0025 else float(r["macro_f1"]) - 10.0,
                float(r["macro_f1"]),
            ),
        )
        _coordinate_search(
            s,
            lambda r: (
                float(r["early_exit_rate"]) if (full_f1 - float(r["macro_f1"])) <= 0.0050 else float(r["macro_f1"]) - 10.0,
                float(r["macro_f1"]),
            ),
        )

    # Also evaluate strict Hard Surface threshold sensitivity around base_init
    hs_sensitivity: list[dict[str, Any]] = []
    for hs_tau in [0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.01]:
        cfg = dict(base_init)
        if "hard_surface" in cfg:
            cfg["hard_surface"] = float(hs_tau)
        hs_sensitivity.append({"hard_surface_threshold": float(hs_tau), **_eval_vec(cfg)})

    all_records = list(visited.values())
    pareto = compute_pareto_frontier(all_records)
    ops = select_operating_points(all_records, full_ensemble_macro_f1=full_f1)

    return {
        "initial_thresholds": base_init,
        "n_candidates_evaluated": int(len(all_records)),
        "operating_points": ops,
        "pareto_frontier": pareto,
        "hard_surface_sensitivity": hs_sensitivity,
        "top_10_by_macro_f1": sorted(all_records, key=lambda r: r["macro_f1"], reverse=True)[:10],
    }
