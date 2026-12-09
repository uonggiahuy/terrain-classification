"""Standardized patch prediction I/O contract for ML, CNN, Ensemble, and Simulation.

Raw input across all terrain models is a 64x64 RGB uint8 patch.
- Traditional ML branch: RGB patch -> FeatureExtractor (1822-d) -> fitted Pipeline -> output.
- Custom CNN branch: RGB patch -> CNN normalization transform -> PyTorch model.eval() -> output.

Scaffold specification only: no model loading, feature extraction, or training on import.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence, TypedDict


class PredictionResult(TypedDict):
    """Standardized single-patch prediction payload shared across all model families.

    Note: Uncalibrated model confidence or softmax scores must not be interpreted
    as verified, calibrated probabilities. SVM requires explicit probability
    estimation or calibration before Soft Voting.
    """

    predicted_class: str
    predicted_class_index: int
    confidence: float | None
    probabilities: dict[str, float] | None


@dataclass(frozen=True)
class ClassMappingContract:
    """Canonical class-name <-> integer-index contract shared during integration."""

    class_names: tuple[str, ...]
    class_to_index: dict[str, int]
    index_to_class: dict[int, str]

    @classmethod
    def from_class_to_index(cls, mapping: dict[str, int]) -> ClassMappingContract:
        """Construct a validated bidirectional mapping with contiguous indices 0..K-1."""
        if not mapping or sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError("Class mapping must assign contiguous integer IDs 0..K-1.")
        ordered = tuple(sorted(mapping, key=mapping.__getitem__))
        index_to_class = {idx: name for name, idx in mapping.items()}
        return cls(class_names=ordered, class_to_index=dict(mapping), index_to_class=index_to_class)


class BasePatchPredictor(ABC):
    """Abstract adapter enforcing a uniform RGB 64x64 patch prediction interface."""

    @abstractmethod
    def predict_patch(self, rgb_patch: Any) -> PredictionResult:
        """Predict terrain class and class-aligned probabilities for one 64x64 RGB uint8 patch."""

    @abstractmethod
    def predict_batch(self, rgb_patches: Sequence[Any]) -> list[PredictionResult]:
        """Predict terrain classes and class-aligned probabilities for a batch of 64x64 RGB patches."""
