"""Weighted Soft Voting primitives and strict weight validation for Terrain Ensemble.

Import-safe: no model loading, dataset reading, or heavy computation on import.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .model_adapters import CANONICAL_CLASS_NAMES, validate_probabilities


def validate_weights(
    weights: Mapping[str, float],
    model_names: Sequence[str] | None = None,
    atol: float = 1e-6,
) -> dict[str, float]:
    """Validate non-negative fusion weights summing to 1.0."""
    if not weights:
        raise ValueError("Ensemble fusion weights must not be empty.")
    keys = list(model_names) if model_names is not None else list(weights.keys())
    cleaned: dict[str, float] = {}
    for name in keys:
        if name not in weights:
            raise KeyError(f"Missing weight for model {name!r}.")
        val = float(weights[name])
        if not np.isfinite(val) or val < -atol:
            raise ValueError(f"Weight for {name!r} must be finite and non-negative, got {val!r}.")
        cleaned[name] = 0.0 if val < 0.0 else val

    total = float(sum(cleaned.values()))
    if abs(total - 1.0) > atol:
        raise ValueError(f"Fusion weights must sum to 1.0 (got {total:.8f}): {cleaned}")
    # Normalize slight floating-point drift only when total differs noticeably from 1.0.
    if total > 0.0 and abs(total - 1.0) > 1e-12:
        cleaned = {k: float(v / total) for k, v in cleaned.items()}
    else:
        cleaned = {k: round(float(v), 12) for k, v in cleaned.items()}
    return cleaned


def active_secondary_models(
    weights: Mapping[str, float],
    secondary_names: Sequence[str] = ("knn", "svm", "rf"),
    skip_zero_weight: bool = True,
    tol: float = 1e-12,
) -> list[str]:
    """Return secondary model names that should be executed during fallback."""
    validated = validate_weights(weights)
    if not skip_zero_weight:
        return [name for name in secondary_names if name in validated]
    return [name for name in secondary_names if validated.get(name, 0.0) > tol]


def weighted_soft_voting(
    probs_by_model: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    num_classes: int = len(CANONICAL_CLASS_NAMES),
) -> np.ndarray:
    """Compute weighted probability fusion: sum_m w_m * P_m(c | x).

    Models with weight == 0.0 are safely skipped without requiring their array
    to be materialized (useful when zero-weight ablation or pruned deployment is active).
    """
    validated = validate_weights(weights)
    nonzero_items = [(name, w) for name, w in validated.items() if w > 0.0]
    if not nonzero_items:
        raise ValueError("At least one model weight must be positive.")

    n_samples: int | None = None
    fused: np.ndarray | None = None
    for name, weight in nonzero_items:
        if name not in probs_by_model:
            raise KeyError(f"Missing probability matrix for weighted model {name!r}.")
        probs = validate_probabilities(probs_by_model[name], num_classes=num_classes)
        if n_samples is None:
            n_samples = probs.shape[0]
            fused = np.zeros((n_samples, num_classes), dtype=np.float64)
        elif probs.shape[0] != n_samples:
            raise ValueError(
                f"Sample count mismatch for model {name!r}: expected {n_samples}, got {probs.shape[0]}."
            )
        fused += weight * probs

    assert fused is not None
    row_sums = fused.sum(axis=1, keepdims=True)
    fused = np.divide(fused, np.where(row_sums > 0.0, row_sums, 1.0))
    return validate_probabilities(fused, num_classes=num_classes)
