"""Ensemble Learning interfaces and probability alignment helpers.

Delegates Confidence-based Adaptive Ensemble execution to ``src.ensemble`` while
preserving backward-compatible ``EnsembleConfig`` and ``TerrainEnsemble`` APIs.

Import-safe: no model loading, probability calibration, voting, weight tuning,
checkpoint creation, or data access on import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from src.ensemble.adaptive_ensemble import AdaptiveEnsemble
from src.ensemble.model_adapters import (
    CANONICAL_CLASS_NAMES,
    align_probability_columns,
    normalize_rgb_batch,
    normalize_rgb_patch,
    validate_probabilities,
)
from src.ensemble.weighted_voting import validate_weights, weighted_soft_voting
from src.inference.patch_predictor import BasePatchPredictor, PredictionResult

EnsembleMethod = Literal[
    "hard_voting",
    "soft_voting",
    "weighted_soft_voting",
    "adaptive_weighted_soft_voting",
]


@dataclass(frozen=True)
class EnsembleConfig:
    """Configuration contract for terrain ensemble prediction and validation tuning."""

    method: EnsembleMethod = "weighted_soft_voting"
    class_names: tuple[str, ...] = CANONICAL_CLASS_NAMES
    model_names: tuple[str, ...] = ("knn", "svm", "random_forest", "cnn")
    weights: dict[str, float] | None = None
    calibration_required: tuple[str, ...] = ("svm",)
    metadata: dict[str, Any] = field(default_factory=dict)


def align_probabilities_by_class_name(
    probabilities: dict[str, float],
    target_class_names: Sequence[str],
    atol: float = 1e-4,
) -> list[float]:
    """Align a model's class-name probability map to the shared canonical class order."""
    target = [str(c) for c in target_class_names]
    if set(probabilities.keys()) != set(target):
        raise ValueError(
            f"Probability map keys {sorted(probabilities.keys())} do not match target classes {target}."
        )
    row = np.array([[float(probabilities[c]) for c in target]], dtype=np.float64)
    validated = validate_probabilities(row, num_classes=len(target), atol=atol)
    return [float(v) for v in validated[0].tolist()]


class TerrainEnsemble(BasePatchPredictor):
    """Unified wrapper over `AdaptiveEnsemble` or dictionary-backed `BasePatchPredictor`s."""

    def __init__(
        self,
        config: EnsembleConfig,
        predictors: dict[str, Any] | None = None,
        adaptive_ensemble: AdaptiveEnsemble | None = None,
    ) -> None:
        self.config = config
        self.predictors = dict(predictors) if predictors is not None else {}
        self.adaptive_ensemble = adaptive_ensemble

    def validate_alignment(self) -> None:
        """Verify canonical class ordering and finite normalized weights."""
        if self.adaptive_ensemble is not None:
            if tuple(self.adaptive_ensemble.class_names) != tuple(self.config.class_names):
                raise ValueError(
                    f"AdaptiveEnsemble classes {self.adaptive_ensemble.class_names} != config {self.config.class_names}"
                )
        if self.config.weights is not None:
            validate_weights(self.config.weights)

    def predict_patch(self, rgb_patch: Any) -> PredictionResult:
        """Predict a single 64x64 RGB uint8 patch via configured ensemble rule."""
        patch = normalize_rgb_patch(rgb_patch)
        return self.predict_batch([patch])[0]

    def predict_batch(self, rgb_patches: Sequence[Any]) -> list[PredictionResult]:
        """Predict a batch of 64x64 RGB uint8 patches via AdaptiveEnsemble or soft voting."""
        patches = normalize_rgb_batch(rgb_patches)
        if not patches:
            return []
        if self.adaptive_ensemble is not None:
            out: list[PredictionResult] = []
            for item in self.adaptive_ensemble.predict_batch(patches):
                probs = item["probabilities"]
                out.append({
                    "predicted_class": item["class_name"],
                    "predicted_class_index": int(item["class_id"]),
                    "confidence": float(item["confidence"]),
                    "probabilities": {
                        name: float(probs[idx]) for idx, name in enumerate(self.config.class_names)
                    },
                })
            return out

        if not self.predictors:
            raise RuntimeError("TerrainEnsemble has neither an AdaptiveEnsemble nor component predictors.")
        probs_by_model: dict[str, np.ndarray] = {}
        for name, pred in self.predictors.items():
            if hasattr(pred, "predict_proba"):
                probs_by_model[name] = np.asarray(pred.predict_proba(patches), dtype=np.float64)
            else:
                batch_res = pred.predict_batch(patches)
                probs_by_model[name] = np.asarray(
                    [align_probabilities_by_class_name(r["probabilities"], self.config.class_names) for r in batch_res],
                    dtype=np.float64,
                )
        weights = self.config.weights or {name: 1.0 / len(probs_by_model) for name in probs_by_model}
        fused = weighted_soft_voting(probs_by_model, weights, num_classes=len(self.config.class_names))
        out = []
        for row in fused:
            cid = int(np.argmax(row))
            out.append({
                "predicted_class": str(self.config.class_names[cid]),
                "predicted_class_index": cid,
                "confidence": float(row[cid]),
                "probabilities": {
                    str(c): float(row[idx]) for idx, c in enumerate(self.config.class_names)
                },
            })
        return out


__all__ = [
    "AdaptiveEnsemble",
    "EnsembleConfig",
    "EnsembleMethod",
    "TerrainEnsemble",
    "align_probabilities_by_class_name",
    "align_probability_columns",
]
