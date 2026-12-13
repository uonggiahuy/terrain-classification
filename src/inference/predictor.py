"""Unified single-patch and batch inference API (`TerrainClassifier`) for all 5 models.

Supports ``"knn"``, ``"svm"``, ``"random_forest"``, ``"cnn"``, and
``"adaptive_ensemble"`` behind a single input/output contract:

- Input: RGB ``uint8`` NumPy array ``(64, 64, 3)`` (or batch ``(N, 64, 64, 3)`` /
  sequence of ``(64, 64, 3)`` arrays). OpenCV BGR callers must convert with
  ``cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)`` before calling.
- Class mapping: ``grass: 0, gravel: 1, hard_surface: 2, mulch: 3``.
- Output per sample:
  ``class_id``, ``class_name``, ``probabilities``, ``confidence``,
  ``active_models``, ``latency_ms``, ``early_exit``, ``cnn_confidence``, ``metadata``.

Decision policy notes matching Final Test evaluation:
- ``svm`` preserves raw ``LinearSVC`` margin argmax (``pipeline.predict``) for
  ``class_id`` / ``class_name``, while returning calibrated probabilities from the
  locked ``multinomial_logistic`` margin calibrator (``confidence = probs[class_id]``).
- ``adaptive_ensemble`` uses locked ``ENS03_class_balanced``:
  ``weights={cnn: 0.41, knn: 0.00, svm: 0.48, rf: 0.11}``,
  ``class_thresholds={grass: 0.50, gravel: 0.80, hard_surface: 0.80, mulch: 0.50}``,
  ``CNN T = 1.3414918799959246``, ``load_inactive=False`` (KNN never loaded).

Import-safe: zero model loading, data access, or GPU init on import.
"""

from __future__ import annotations

import copy
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .model_loader import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    CANONICAL_THRESHOLDS_LOCKED,
    CANONICAL_WEIGHTS_LOCKED,
    LOCKED_CNN_TEMPERATURE,
    SUPPORTED_MODEL_NAMES,
    load_terrain_model,
)

EXPECTED_PATCH_SHAPE: tuple[int, int, int] = (64, 64, 3)
_ADAPTER_KEY_TO_CANONICAL: dict[str, str] = {
    "cnn": "cnn",
    "svm": "svm",
    "rf": "random_forest",
    "random_forest": "random_forest",
    "knn": "knn",
}


def validate_rgb_patch_array(rgb_patch: Any) -> np.ndarray:
    """Validate one (64, 64, 3) uint8 RGB NumPy array strictly."""
    if not isinstance(rgb_patch, np.ndarray):
        raise TypeError(
            f"Expected numpy.ndarray of shape {EXPECTED_PATCH_SHAPE} and dtype uint8, "
            f"got {type(rgb_patch)!r}."
        )
    if rgb_patch.shape != EXPECTED_PATCH_SHAPE or rgb_patch.dtype != np.uint8:
        raise ValueError(
            f"Expected RGB uint8 NumPy array with shape {EXPECTED_PATCH_SHAPE}, got "
            f"shape={rgb_patch.shape}, dtype={rgb_patch.dtype}. Note: OpenCV BGR frames "
            "must be converted with cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)."
        )
    return np.ascontiguousarray(rgb_patch)


def validate_rgb_batch_arrays(rgb_patches: Any) -> list[np.ndarray]:
    """Validate a 4D (N, 64, 64, 3) uint8 ndarray or sequence of (64, 64, 3) ndarrays."""
    if isinstance(rgb_patches, np.ndarray):
        if rgb_patches.ndim != 4 or rgb_patches.shape[1:] != EXPECTED_PATCH_SHAPE or rgb_patches.dtype != np.uint8:
            raise ValueError(
                f"Expected batch uint8 NumPy array with shape (N, 64, 64, 3), got "
                f"shape={rgb_patches.shape}, dtype={rgb_patches.dtype}."
            )
        if rgb_patches.shape[0] == 0:
            return []
        return [np.ascontiguousarray(rgb_patches[i]) for i in range(rgb_patches.shape[0])]

    if isinstance(rgb_patches, Sequence) and not isinstance(rgb_patches, (str, bytes, bytearray)):
        return [validate_rgb_patch_array(item) for item in rgb_patches]

    raise TypeError(
        "Expected 4D (N, 64, 64, 3) uint8 ndarray or sequence of (64, 64, 3) uint8 ndarrays, "
        f"got {type(rgb_patches)!r}."
    )


def _canonicalize_active_models(names: Sequence[str]) -> list[str]:
    """Map internal adapter keys (e.g. 'rf') to canonical TerrainClassifier names."""
    return [_ADAPTER_KEY_TO_CANONICAL.get(str(name), str(name)) for name in names]


class TerrainClassifier:
    """Unified terrain patch classifier covering KNN, SVM, RF, MSR-TerrainCNN, and Adaptive Ensemble."""

    CLASS_NAMES: tuple[str, ...] = CANONICAL_CLASS_NAMES
    CLASS_TO_INDEX: dict[str, int] = dict(CANONICAL_CLASS_TO_INDEX)
    SUPPORTED_MODELS: tuple[str, ...] = SUPPORTED_MODEL_NAMES

    def __init__(
        self,
        model_name: str = "adaptive_ensemble",
        device: str = "auto",
        package_root: str | Path | None = None,
        checkpoint_overrides: Mapping[str, str | Path] | None = None,
    ) -> None:
        handle = load_terrain_model(
            model_name=model_name,
            device=device,
            package_root=package_root,
            checkpoint_overrides=checkpoint_overrides,
        )
        self.model_name: str = handle["model_name"]
        self.package_root: Path = handle["package_root"]
        self.device: torch.device = handle["device"]
        self.artifact_paths: dict[str, Any] = dict(handle["artifact_paths"])
        self._adapter: Any = handle.get("adapter")
        self._ensemble: Any = handle.get("ensemble")
        self._feature_extractor: Any = handle.get("feature_extractor")
        self._uses_cuda: bool = (
            self.device.type == "cuda"
            and self.model_name in ("cnn", "adaptive_ensemble")
            and torch.cuda.is_available()
        )

    def _sync_cuda_if_needed(self) -> None:
        if self._uses_cuda:
            torch.cuda.synchronize(self.device)

    def reset_counters(self) -> None:
        """Reset internal component invocation counters (useful for instrumentation tests)."""
        if self._ensemble is not None:
            self._ensemble.reset_counters()
            return
        if self._feature_extractor is not None:
            self._feature_extractor.reset_counters()
        if self._adapter is not None:
            self._adapter.reset_counters()

    def get_call_counts(self) -> dict[str, int]:
        """Return component invocation counts since initialization or last reset."""
        if self._ensemble is not None:
            counts = self._ensemble.get_call_counts()
            return {
                "cnn": int(counts.get("cnn", 0)),
                "feature_extractor": int(counts.get("feature_extractor", 0)),
                "feature_extractor_samples": int(
                    getattr(self._ensemble.feature_extractor, "sample_count", 0)
                ),
                "knn": int(counts.get("knn", 0)),
                "svm": int(counts.get("svm", 0)),
                "random_forest": int(counts.get("rf", 0)),
            }
        return {
            self.model_name: int(getattr(self._adapter, "call_count", 0)),
            "feature_extractor": int(getattr(self._feature_extractor, "call_count", 0))
            if self._feature_extractor is not None
            else 0,
            "feature_extractor_samples": int(getattr(self._feature_extractor, "sample_count", 0))
            if self._feature_extractor is not None
            else 0,
        }

    def get_model_info(self) -> dict[str, Any]:
        """Inspect loaded model identity, device, class mapping, and locked configuration."""
        info: dict[str, Any] = {
            "model_name": self.model_name,
            "device": str(self.device),
            "class_names": list(self.CLASS_NAMES),
            "class_to_index": dict(self.CLASS_TO_INDEX),
            "package_root": str(self.package_root),
            "artifact_paths": dict(self.artifact_paths),
        }
        if self.model_name == "adaptive_ensemble" and self._ensemble is not None:
            info["ensemble_config"] = {
                "run_id": "final_test_adaptive_ens_rugd_hs_v1",
                "configuration": "ENS03_class_balanced",
                "gating_mode": self._ensemble.gating_mode,
                "weights": dict(CANONICAL_WEIGHTS_LOCKED),
                "class_thresholds": dict(CANONICAL_THRESHOLDS_LOCKED),
                "cnn_temperature": LOCKED_CNN_TEMPERATURE,
                "skip_zero_weight_models": bool(self._ensemble.skip_zero_weight_models),
                "loaded_secondary_models": _canonicalize_active_models(
                    list(self._ensemble.secondary_adapters.keys())
                ),
            }
        elif self.model_name == "svm":
            info["decision_policy"] = (
                "class_id/class_name follow LinearSVC pipeline.predict() margin argmax "
                "(matching TEST02_SVM); probabilities use frozen multinomial_logistic calibrator."
            )
        return info

    def predict(
        self,
        rgb_patch: np.ndarray,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Predict terrain class and calibrated/model probabilities for one 64x64 RGB uint8 patch."""
        patch = validate_rgb_patch_array(rgb_patch)
        meta_list = [metadata] if metadata is not None else None
        return self.predict_batch([patch], metadata_list=meta_list, cnn_batch_size=1)[0]

    def predict_batch(
        self,
        rgb_patches: np.ndarray | Sequence[np.ndarray],
        metadata_list: Sequence[Mapping[str, Any] | None] | None = None,
        cnn_batch_size: int = 256,
    ) -> list[dict[str, Any]]:
        """Predict a batch of 64x64 RGB uint8 patches and optionally preserve per-sample metadata."""
        patches = validate_rgb_batch_arrays(rgb_patches)
        n = len(patches)
        if metadata_list is not None:
            if len(metadata_list) != n:
                raise ValueError(
                    f"metadata_list length ({len(metadata_list)}) does not match batch size ({n})."
                )
        if n == 0:
            return []

        self._sync_cuda_if_needed()
        t0 = time.perf_counter()

        if self.model_name == "adaptive_ensemble":
            out = self._ensemble.predict_batch_detailed(patches, cnn_batch_size=cnn_batch_size)
            self._sync_cuda_if_needed()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_patch_ms = elapsed_ms / float(n)
            raw_results = out["results"]
            final_results: list[dict[str, Any]] = []
            for idx, item in enumerate(raw_results):
                meta_copy = (
                    copy.deepcopy(dict(metadata_list[idx]))
                    if (metadata_list is not None and metadata_list[idx] is not None)
                    else None
                )
                final_results.append({
                    "class_id": int(item["class_id"]),
                    "class_name": str(item["class_name"]),
                    "probabilities": [float(v) for v in item["probabilities"]],
                    "confidence": float(item["confidence"]),
                    "active_models": _canonicalize_active_models(item["active_models"]),
                    "latency_ms": float(per_patch_ms),
                    "early_exit": bool(item["early_exit"]),
                    "cnn_confidence": float(item["cnn_confidence"]),
                    "metadata": meta_copy,
                })
            return final_results

        if self.model_name == "cnn":
            logits = self._adapter.predict_logits(patches, batch_size=cnn_batch_size)
            probs = self._adapter.predict_proba_from_logits(logits, apply_calibration=False)
            self._sync_cuda_if_needed()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_patch_ms = elapsed_ms / float(n)
            preds = np.argmax(probs, axis=1)
            confs = np.max(probs, axis=1)
            return self._build_uniform_results(
                preds=preds,
                probs=probs,
                confs=confs,
                active_models=["cnn"],
                per_patch_ms=per_patch_ms,
                early_exit=None,
                cnn_confidences=confs,
                metadata_list=metadata_list,
            )

        if self.model_name == "svm":
            features = self._feature_extractor.extract_batch(patches)
            raw_preds = self._adapter.predict_raw_from_features(features)
            margins = self._adapter.decision_function_from_features(features)
            cal_probs = self._adapter.predict_proba_from_margins(margins, apply_calibration=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_patch_ms = elapsed_ms / float(n)
            confs = cal_probs[np.arange(n), raw_preds]
            return self._build_uniform_results(
                preds=raw_preds,
                probs=cal_probs,
                confs=confs,
                active_models=["svm"],
                per_patch_ms=per_patch_ms,
                early_exit=None,
                cnn_confidences=None,
                metadata_list=metadata_list,
            )

        # knn or random_forest
        probs = self._adapter.predict_proba(patches, apply_calibration=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_patch_ms = elapsed_ms / float(n)
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        return self._build_uniform_results(
            preds=preds,
            probs=probs,
            confs=confs,
            active_models=[self.model_name],
            per_patch_ms=per_patch_ms,
            early_exit=None,
            cnn_confidences=None,
            metadata_list=metadata_list,
        )

    def _build_uniform_results(
        self,
        preds: np.ndarray,
        probs: np.ndarray,
        confs: np.ndarray,
        active_models: Sequence[str],
        per_patch_ms: float,
        early_exit: bool | None,
        cnn_confidences: np.ndarray | None,
        metadata_list: Sequence[Mapping[str, Any] | None] | None,
    ) -> list[dict[str, Any]]:
        """Assemble standardized output dictionaries across single-model predictors."""
        n = int(probs.shape[0])
        out: list[dict[str, Any]] = []
        active_list = list(active_models)
        for i in range(n):
            cid = int(preds[i])
            meta_copy = (
                copy.deepcopy(dict(metadata_list[i]))
                if (metadata_list is not None and metadata_list[i] is not None)
                else None
            )
            out.append({
                "class_id": cid,
                "class_name": self.CLASS_NAMES[cid],
                "probabilities": [float(v) for v in probs[i].tolist()],
                "confidence": float(confs[i]),
                "active_models": list(active_list),
                "latency_ms": float(per_patch_ms),
                "early_exit": early_exit,
                "cnn_confidence": float(cnn_confidences[i]) if cnn_confidences is not None else None,
                "metadata": meta_copy,
            })
        return out


__all__ = [
    "EXPECTED_PATCH_SHAPE",
    "TerrainClassifier",
    "validate_rgb_batch_arrays",
    "validate_rgb_patch_array",
]
