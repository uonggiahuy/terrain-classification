"""Unified terrain inference package exposing ``TerrainClassifier`` and batch CLI helpers.

Import-safe: zero checkpoint loading, dataset reading, or heavy framework cycles on import.
"""

from __future__ import annotations

from typing import Any

from .model_loader import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    CANONICAL_INDEX_TO_CLASS,
    SUPPORTED_MODEL_NAMES,
    load_terrain_model,
    resolve_package_root,
)
from .patch_predictor import BasePatchPredictor, ClassMappingContract, PredictionResult
from .predictor import (
    EXPECTED_PATCH_SHAPE,
    TerrainClassifier,
    validate_rgb_batch_arrays,
    validate_rgb_patch_array,
)

__all__ = [
    "BasePatchPredictor",
    "CANONICAL_CLASS_NAMES",
    "CANONICAL_CLASS_TO_INDEX",
    "CANONICAL_INDEX_TO_CLASS",
    "ClassMappingContract",
    "EXPECTED_PATCH_SHAPE",
    "PredictionResult",
    "REQUIRED_OUTPUT_COLUMNS",
    "SUPPORTED_MODEL_NAMES",
    "TerrainClassifier",
    "load_terrain_model",
    "resolve_package_root",
    "run_batch_inference",
    "validate_rgb_batch_arrays",
    "validate_rgb_patch_array",
]


def __getattr__(name: str) -> Any:
    if name in ("REQUIRED_OUTPUT_COLUMNS", "run_batch_inference"):
        from . import batch_runner

        return getattr(batch_runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
