"""Simplex Grid Search and multi-criteria analysis for Weighted Soft Voting.

Import-safe: no model loading or data access on import.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.models.cnn_utils import compute_hard_surface_and_error_metrics
from sklearn.metrics import confusion_matrix

from .model_adapters import CANONICAL_CLASS_NAMES
from .weighted_voting import weighted_soft_voting


def generate_simplex_grid(
    model_names: Sequence[str] = ("cnn", "knn", "svm", "rf"),
    step: float = 0.05,
) -> list[dict[str, float]]:
    """Generate exact non-negative weight vectors summing to 1.0 on a simplex grid."""
    names = [str(n) for n in model_names]
    units = int(round(1.0 / float(step)))
    if not np.isclose(units * float(step), 1.0, atol=1e-6):
        raise ValueError(f"Grid step {step!r} must evenly divide 1.0 (e.g. 0.05, 0.10).")

    results: list[dict[str, float]] = []

    def _recurse(idx: int, remaining: int, current: list[int]) -> None:
        if idx == len(names) - 1:
            vec = current + [remaining]
            results.append({name: round(val * float(step), 6) for name, val in zip(names, vec)})
            return
        for k in range(remaining + 1):
            _recurse(idx + 1, remaining - k, current + [k])

    _recurse(0, units, [])
    return results


def _generate_local_refinement(
    center: Mapping[str, float],
    model_names: Sequence[str],
    coarse_step: float = 0.05,
    fine_step: float = 0.01,
) -> list[dict[str, float]]:
    """Generate integer simplex candidates within +/- coarse_step of `center`."""
    units = int(round(1.0 / float(fine_step)))
    radius = int(round(float(coarse_step) / float(fine_step)))
    base = [int(round(center[n] / float(fine_step))) for n in model_names]
    lows = [max(0, b - radius) for b in base]
    highs = [min(units, b + radius) for b in base]

    candidates: list[dict[str, float]] = []

    def _rec(idx: int, remaining: int, cur: list[int]) -> None:
        if idx == len(model_names) - 1:
            if lows[idx] <= remaining <= highs[idx]:
                vec = cur + [remaining]
                candidates.append(
                    {n: round(v * float(fine_step), 6) for n, v in zip(model_names, vec)}
                )
            return
        min_v = max(lows[idx], remaining - sum(highs[idx + 1 :]))
        max_v = min(highs[idx], remaining - sum(lows[idx + 1 :]))
        for val in range(min_v, max_v + 1):
            _rec(idx + 1, remaining - val, cur + [val])

    _rec(0, units, [])
    return candidates


def evaluate_weight_candidate(
    probs_by_model: Mapping[str, np.ndarray],
    y_true: Sequence[int],
    weights: Mapping[str, float],
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
) -> dict[str, Any]:
    """Evaluate one fusion weight vector on Macro-F1, Accuracy, Balanced Acc, and Hard Surface."""
    y = np.asarray(y_true, dtype=np.int64)
    fused = weighted_soft_voting(probs_by_model, weights, num_classes=len(class_names))
    y_pred = np.argmax(fused, axis=1)

    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y, y_pred))
    bal_acc = float(balanced_accuracy_score(y, y_pred))
    macro_f1 = float(f1_score(y, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y, y_pred, labels=labels)
    hs_metrics, critical_errors = compute_hard_surface_and_error_metrics(cm, class_names)
    hs = hs_metrics or {"precision": 0.0, "recall": 0.0, "f1": 0.0, "patch_level_iou": 0.0}

    return {
        "weights": {k: float(weights[k]) for k in weights},
        "active_models": [k for k, v in weights.items() if float(v) > 0.0],
        "macro_f1": macro_f1,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "hard_surface_precision": float(hs["precision"]),
        "hard_surface_recall": float(hs["recall"]),
        "hard_surface_f1": float(hs["f1"]),
        "hard_surface_iou": float(hs["patch_level_iou"]),
        "gravel_to_hard_surface": int(critical_errors["gravel_to_hard_surface"]),
        "total_false_hard_surface": int(critical_errors["total_false_hard_surface"]),
    }


def optimize_weights(
    probs_by_model: Mapping[str, np.ndarray],
    y_true: Sequence[int],
    model_names: Sequence[str] = ("cnn", "knn", "svm", "rf"),
    step: float = 0.05,
    refine_step: float | None = 0.01,
    refine_top_k: int = 5,
    hs_precision_f1_tolerance: float = 0.0025,
) -> dict[str, Any]:
    """Find optimal Weighted Soft Voting weights using Simplex Grid Search + local refinement.

    Never reads test data; reports best Macro-F1 config, best Hard-Surface-Precision
    config within `hs_precision_f1_tolerance` of top Macro-F1, and zero-weight subset
    ablations to verify which secondary models actually contribute.
    """
    names = [str(n) for n in model_names]
    coarse_grid = generate_simplex_grid(model_names=names, step=step)

    seen_keys: set[tuple[float, ...]] = set()
    evaluated: list[dict[str, Any]] = []

    def _key(w: Mapping[str, float]) -> tuple[float, ...]:
        return tuple(round(float(w[n]), 6) for n in names)

    for w in coarse_grid:
        k = _key(w)
        if k in seen_keys:
            continue
        seen_keys.add(k)
        evaluated.append(evaluate_weight_candidate(probs_by_model, y_true, w))

    evaluated.sort(
        key=lambda r: (r["macro_f1"], r["hard_surface_precision"], r["accuracy"]),
        reverse=True,
    )

    if refine_step is not None and 0.0 < float(refine_step) < float(step):
        top_centers = [row["weights"] for row in evaluated[: max(1, int(refine_top_k))]]
        for center in top_centers:
            for w in _generate_local_refinement(center, names, coarse_step=step, fine_step=refine_step):
                k = _key(w)
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                evaluated.append(evaluate_weight_candidate(probs_by_model, y_true, w))
        evaluated.sort(
            key=lambda r: (r["macro_f1"], r["hard_surface_precision"], r["accuracy"]),
            reverse=True,
        )

    best_macro_f1 = evaluated[0]
    top_f1 = float(best_macro_f1["macro_f1"])
    within_tol = [r for r in evaluated if (top_f1 - float(r["macro_f1"])) <= float(hs_precision_f1_tolerance)]
    best_hs_tradeoff = max(
        within_tol,
        key=lambda r: (r["hard_surface_precision"], r["hard_surface_f1"], r["macro_f1"]),
    )

    # Best config for each subset size / active secondary combination (including zero-weight ablations)
    subset_best: dict[str, dict[str, Any]] = {}
    for row in evaluated:
        subset_key = "+".join(sorted(row["active_models"]))
        if subset_key not in subset_best:
            subset_best[subset_key] = row

    equal_weights = {n: round(1.0 / len(names), 6) for n in names}
    equal_weights_result = evaluate_weight_candidate(probs_by_model, y_true, equal_weights)

    zero_weight_ablations = {
        "equal_soft_voting_025": equal_weights_result,
        "cnn_only": subset_best.get("cnn"),
        "without_knn": max(
            [r for r in evaluated if r["weights"].get("knn", 0.0) == 0.0],
            key=lambda r: r["macro_f1"],
        ),
        "without_svm": max(
            [r for r in evaluated if r["weights"].get("svm", 0.0) == 0.0],
            key=lambda r: r["macro_f1"],
        ),
        "without_rf": max(
            [r for r in evaluated if r["weights"].get("rf", 0.0) == 0.0],
            key=lambda r: r["macro_f1"],
        ),
        "per_active_subset_best": list(subset_best.values()),
    }

    return {
        "n_candidates_evaluated": int(len(evaluated)),
        "coarse_step": float(step),
        "refine_step": float(refine_step) if refine_step is not None else None,
        "best_macro_f1": best_macro_f1,
        "best_hard_surface_tradeoff": best_hs_tradeoff,
        "equal_weights_result": equal_weights_result,
        "hs_precision_f1_tolerance": float(hs_precision_f1_tolerance),
        "zero_weight_ablations": zero_weight_ablations,
        "top_10_candidates": evaluated[:10],
        "top_15_candidates": evaluated[:15],
        "all_candidates": evaluated,
    }
