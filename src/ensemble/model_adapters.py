"""Unified 64x64 RGB model adapters for CNN, KNN, SVM, and Random Forest.

Enforces consistent `(N, 4)` probability matrices aligned to the canonical class
order ``["grass", "gravel", "hard_surface", "mulch"]`` without changing base
model preprocessing (CNN RGB normalization, KNN per-block L2 normalization, and
embedded sklearn Pipelines for SVM / Random Forest).

Import-safe: no checkpoints or datasets are loaded on import.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import warnings

import joblib
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from src.features.feature_extractor import FeatureExtractor
from src.models.cnn import build_cnn

CANONICAL_CLASS_NAMES: tuple[str, ...] = ("grass", "gravel", "hard_surface", "mulch")
CANONICAL_CLASS_TO_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(CANONICAL_CLASS_NAMES)
}
CANONICAL_INDEX_TO_CLASS: dict[int, str] = {
    idx: name for idx, name in enumerate(CANONICAL_CLASS_NAMES)
}


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' into a torch.device."""
    if isinstance(device, torch.device):
        return device
    text = str(device).strip().lower()
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(text)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def normalize_rgb_patch(image: Any, expected_size: int = 64) -> np.ndarray:
    """Convert a 64x64 RGB input (ndarray, PIL.Image, or file path) into uint8 ndarray."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(image)

    expected_shape = (expected_size, expected_size, 3)
    if arr.shape != expected_shape or arr.dtype != np.uint8:
        raise ValueError(
            f"Expected RGB uint8 patch with shape {expected_shape}, got shape={arr.shape}, dtype={arr.dtype}"
        )
    return arr


def normalize_rgb_batch(images: Any, expected_size: int = 64) -> list[np.ndarray]:
    """Normalize a single 64x64x3 patch or a sequence / 4D array into a list of RGB patches."""
    if isinstance(images, (str, Path, Image.Image)):
        return [normalize_rgb_patch(images, expected_size=expected_size)]
    if isinstance(images, np.ndarray):
        if images.ndim == 3:
            return [normalize_rgb_patch(images, expected_size=expected_size)]
        if images.ndim == 4:
            if images.shape[0] == 0:
                return []
            return [normalize_rgb_patch(images[i], expected_size=expected_size) for i in range(images.shape[0])]
        raise ValueError(f"Expected 3D or 4D RGB array, got shape={images.shape}")
    if isinstance(images, Sequence):
        return [normalize_rgb_patch(item, expected_size=expected_size) for item in images]
    raise TypeError(f"Unsupported patch batch container: {type(images)!r}")


def align_probability_columns(
    matrix: np.ndarray,
    source_classes: Sequence[str],
    target_classes: Sequence[str] = CANONICAL_CLASS_NAMES,
) -> np.ndarray:
    """Reorder columns of an `(N, C)` array from source_classes to target_classes."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    src_list = [str(c) for c in source_classes]
    tgt_list = [str(c) for c in target_classes]
    if len(src_list) != len(tgt_list) or set(src_list) != set(tgt_list):
        raise ValueError(
            f"Class set mismatch: source={src_list} vs target={tgt_list}"
        )
    if arr.ndim != 2 or arr.shape[1] != len(src_list):
        raise ValueError(
            f"Expected shape (N, {len(src_list)}), got {arr.shape}"
        )
    if src_list == tgt_list:
        return arr
    src_index = {name: idx for idx, name in enumerate(src_list)}
    col_order = [src_index[name] for name in tgt_list]
    return arr[:, col_order]


def validate_probabilities(
    probs: np.ndarray,
    num_classes: int = len(CANONICAL_CLASS_NAMES),
    atol: float = 1e-4,
) -> np.ndarray:
    """Validate `(N, C)` finite non-negative probabilities summing to 1 per row."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != num_classes:
        raise ValueError(f"Expected probabilities with shape (N, {num_classes}), got {arr.shape}")
    if arr.shape[0] == 0:
        return arr
    if not np.isfinite(arr).all():
        raise ValueError("Probabilities contain NaN or Inf.")
    if (arr < -1e-9).any():
        raise ValueError(f"Probabilities contain negative entries (min={arr.min():.6e}).")
    arr = np.clip(arr, 0.0, 1.0)
    row_sums = arr.sum(axis=1)
    max_err = float(np.max(np.abs(row_sums - 1.0)))
    if max_err > atol:
        raise ValueError(f"Probability row sums deviate from 1.0 (max |sum - 1| = {max_err:.6e}).")
    return arr / row_sums[:, None]


def l2_normalize_per_block(
    features: np.ndarray,
    blocks: Sequence[Sequence[int] | np.ndarray],
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply exact block-wise L2 normalization matching KNN training checkpoint."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    out = np.array(arr, dtype=np.float32, copy=True)
    for block in blocks:
        idx = np.asarray(block, dtype=np.int64)
        sub = out[:, idx]
        norms = np.linalg.norm(sub, axis=1, keepdims=True)
        norms = np.where(norms > eps, norms, np.float32(1.0))
        out[:, idx] = sub / norms
    return out


class HandcraftedFeatureExtractorAdapter:
    """Instrumentable wrapper over deterministic `FeatureExtractor` (1,822-d HSV+LBP+HOG)."""

    def __init__(self, feature_config_path: str | Path | None = None) -> None:
        self.extractor = FeatureExtractor(config_path=feature_config_path)
        self.call_count: int = 0
        self.sample_count: int = 0

    @property
    def feature_dim(self) -> int:
        return self.extractor.feature_dim

    def get_feature_names(self) -> list[str]:
        return self.extractor.get_feature_names()

    def reset_counters(self) -> None:
        """Reset instrumentation call and sample counters."""
        self.call_count = 0
        self.sample_count = 0

    def extract(self, image: Any) -> np.ndarray:
        """Extract one 1,822-d float32 feature vector from a 64x64 RGB uint8 patch."""
        patch = normalize_rgb_patch(image)
        self.call_count += 1
        self.sample_count += 1
        return self.extractor.extract(patch)

    def extract_batch(self, images: Any) -> np.ndarray:
        """Extract `(N, 1822)` float32 feature vectors for a batch of 64x64 RGB patches."""
        patches = normalize_rgb_batch(images)
        self.call_count += 1
        self.sample_count += len(patches)
        if not patches:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        return self.extractor.extract_batch(patches)


class BaseEnsembleAdapter(ABC):
    """Abstract adapter enforcing uniform prediction contract and call tracking."""

    model_key: str = "base"

    def __init__(self, target_classes: Sequence[str] = CANONICAL_CLASS_NAMES) -> None:
        self.target_classes: tuple[str, ...] = tuple(str(c) for c in target_classes)
        self.class_to_index: dict[str, int] = {
            name: idx for idx, name in enumerate(self.target_classes)
        }
        self.call_count: int = 0
        self.sample_count: int = 0
        self.calibrator: Any = None
        self.load_warnings: list[str] = []
        self.checkpoint_load_seconds: float = 0.0

    def reset_counters(self) -> None:
        """Reset call and processed-sample counters."""
        self.call_count = 0
        self.sample_count = 0

    def set_calibrator(self, calibrator: Any | None) -> None:
        """Attach or clear a probability calibrator."""
        self.calibrator = calibrator

    @abstractmethod
    def predict_proba(
        self,
        images: Any,
        apply_calibration: bool = True,
    ) -> np.ndarray:
        """Return `(N, C)` probabilities aligned to `self.target_classes`."""

    def predict(
        self,
        images: Any,
        apply_calibration: bool = True,
    ) -> np.ndarray:
        """Return integer predicted class IDs `(N,)` aligned to `self.target_classes`."""
        probs = self.predict_proba(images, apply_calibration=apply_calibration)
        if probs.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)
        return np.argmax(probs, axis=1).astype(np.int64)


class CNNAdapter(BaseEnsembleAdapter):
    """MSR-TerrainCNN (EXP06) adapter providing raw logits and optional temperature-scaled probs."""

    model_key = "cnn"

    def __init__(
        self,
        checkpoint_path: str | Path,
        metadata_path: str | Path | None = None,
        device: str | torch.device = "auto",
        target_classes: Sequence[str] = CANONICAL_CLASS_NAMES,
        calibrator: Any = None,
    ) -> None:
        super().__init__(target_classes=target_classes)
        self.checkpoint_path = Path(checkpoint_path)
        self.metadata_path = (
            Path(metadata_path)
            if metadata_path is not None
            else self.checkpoint_path.parent / "metadata.json"
        )
        self.device = resolve_device(device)
        t0 = time.perf_counter()
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        required = ("model_state_dict", "architecture_config", "class_mapping", "normalization")
        missing = [k for k in required if k not in ckpt]
        if missing:
            raise ValueError(f"CNN checkpoint {self.checkpoint_path} missing fields: {missing}")

        self.architecture_config: dict[str, Any] = dict(ckpt["architecture_config"])
        self.model = build_cnn(self.architecture_config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.checkpoint_load_seconds = float(time.perf_counter() - t0)

        self.metadata: dict[str, Any] = (
            json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if self.metadata_path.is_file()
            else {}
        )
        raw_mapping: dict[str, int] = dict(ckpt["class_mapping"])
        self.source_classes: tuple[str, ...] = tuple(
            sorted(raw_mapping, key=raw_mapping.__getitem__)
        )
        if set(self.source_classes) != set(self.target_classes):
            raise ValueError(
                f"CNN class mismatch: checkpoint={self.source_classes} vs target={self.target_classes}"
            )
        self.image_size = int(self.architecture_config.get("image_size", 64))
        norm = ckpt["normalization"]
        mean = [float(v) for v in norm["mean"]]
        std = [float(v) for v in norm["std"]]
        if len(mean) != 3 or len(std) != 3 or any(s <= 0 for s in std):
            raise ValueError(f"Invalid CNN normalization statistics: mean={mean}, std={std}")
        self.normalization = {"mean": mean, "std": std}
        self._cpu_mean = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self._cpu_std = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)
        self._tensor_mean = torch.tensor(mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._tensor_std = torch.tensor(std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._pil_to_tensor = transforms.ToTensor()
        self.calibrator = calibrator

    def _prepare_batch_tensor(self, patches: Sequence[np.ndarray]) -> torch.Tensor:
        """Convert `(N, 64, 64, 3)` uint8 patches into normalized `(N, 3, 64, 64)` tensor on device."""
        arr = np.stack(patches, axis=0)  # (N, H, W, 3) uint8
        arr_f = np.transpose(arr.astype(np.float32) * np.float32(1.0 / 255.0), (0, 3, 1, 2))
        normed = (arr_f - self._cpu_mean) / self._cpu_std
        return torch.from_numpy(np.ascontiguousarray(normed)).to(device=self.device)

    def predict_logits(self, images: Any, batch_size: int = 256) -> np.ndarray:
        """Compute raw uncalibrated CNN logits `(N, C)` aligned to `self.target_classes`."""
        patches = normalize_rgb_batch(images, expected_size=self.image_size)
        self.call_count += 1
        self.sample_count += len(patches)
        if not patches:
            return np.empty((0, len(self.target_classes)), dtype=np.float32)

        chunks: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(patches), max(1, int(batch_size))):
                batch = patches[start : start + batch_size]
                x = self._prepare_batch_tensor(batch)
                logits = self.model(x).detach().cpu().numpy().astype(np.float32)
                chunks.append(logits)
        raw_logits = np.concatenate(chunks, axis=0)
        if self.source_classes != self.target_classes:
            src_idx = {name: idx for idx, name in enumerate(self.source_classes)}
            order = [src_idx[name] for name in self.target_classes]
            raw_logits = raw_logits[:, order]
        if not np.isfinite(raw_logits).all():
            raise ValueError("CNN produced NaN or Inf logits.")
        return raw_logits

    def predict_proba_from_logits(
        self,
        logits: np.ndarray,
        apply_calibration: bool = True,
    ) -> np.ndarray:
        """Convert logits `(N, C)` to probabilities using TemperatureScaler if enabled."""
        arr = np.asarray(logits, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return np.empty((0, len(self.target_classes)), dtype=np.float64)
        if apply_calibration and self.calibrator is not None:
            probs = self.calibrator.predict_proba(arr)
        else:
            shifted = arr - np.max(arr, axis=1, keepdims=True)
            exp_scores = np.exp(shifted)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return validate_probabilities(probs, num_classes=len(self.target_classes))

    def predict_proba(
        self,
        images: Any,
        apply_calibration: bool = True,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Run CNN forward pass and return `(N, C)` calibrated/uncalibrated probabilities."""
        logits = self.predict_logits(images, batch_size=batch_size)
        return self.predict_proba_from_logits(logits, apply_calibration=apply_calibration)


class KNNAdapter(BaseEnsembleAdapter):
    """Adapter for KNN dict checkpoint (`best_knn.joblib`) with saved L2_per_block transform."""

    model_key = "knn"

    def __init__(
        self,
        checkpoint_path: str | Path,
        metadata_path: str | Path | None = None,
        feature_extractor: HandcraftedFeatureExtractorAdapter | None = None,
        target_classes: Sequence[str] = CANONICAL_CLASS_NAMES,
        calibrator: Any = None,
    ) -> None:
        super().__init__(target_classes=target_classes)
        self.checkpoint_path = Path(checkpoint_path)
        self.metadata_path = Path(metadata_path) if metadata_path is not None else None
        self.feature_extractor = feature_extractor or HandcraftedFeatureExtractorAdapter()

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            payload = joblib.load(self.checkpoint_path)
        self.checkpoint_load_seconds = float(time.perf_counter() - t0)
        self.load_warnings = [f"{type(w.message).__name__}: {w.message}" for w in captured]

        if not isinstance(payload, Mapping) or "model" not in payload:
            raise ValueError(
                f"Expected KNN checkpoint dict with key 'model' at {self.checkpoint_path}"
            )
        self.estimator = payload["model"]
        self.normalization = str(payload.get("normalization", ""))
        if self.normalization != "L2_per_block":
            raise ValueError(
                f"Unsupported KNN normalization {self.normalization!r}; expected 'L2_per_block'."
            )
        self.blocks = [np.asarray(b, dtype=np.int64) for b in payload["blocks"]]
        self.feature_names = [str(n) for n in payload["feature_names"]]
        if len(self.feature_names) != self.feature_extractor.feature_dim:
            raise ValueError(
                f"KNN feature count {len(self.feature_names)} != extractor dim {self.feature_extractor.feature_dim}"
            )
        ckpt_classes = [str(c) for c in payload["classes"]]
        model_classes = getattr(self.estimator, "classes_", list(range(len(ckpt_classes))))
        # model_classes holds integer codes indexing ckpt["classes"]
        self.source_classes: tuple[str, ...] = tuple(
            ckpt_classes[int(c)] if isinstance(c, (int, np.integer)) else str(c)
            for c in model_classes
        )
        self.metadata: dict[str, Any] = (
            json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if (self.metadata_path is not None and self.metadata_path.is_file())
            else {}
        )
        self.calibrator = calibrator

    def preprocess_features(self, features: np.ndarray) -> np.ndarray:
        """Apply exact L2_per_block normalization saved inside best_knn.joblib."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {arr.shape[1]}")
        return l2_normalize_per_block(arr, self.blocks)

    def predict_proba_from_features(
        self,
        features: np.ndarray,
        apply_calibration: bool = True,
        chunk_size: int = 1024,
    ) -> np.ndarray:
        """Predict aligned KNN probabilities from raw `(N, 1822)` features using bounded RAM chunks."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self.call_count += 1
        self.sample_count += arr.shape[0]
        if arr.shape[0] == 0:
            return np.empty((0, len(self.target_classes)), dtype=np.float64)

        normed = self.preprocess_features(arr)
        step = max(1, int(chunk_size))
        if normed.shape[0] <= step:
            probs = self.estimator.predict_proba(normed)
        else:
            probs = np.concatenate(
                [self.estimator.predict_proba(normed[s : s + step]) for s in range(0, normed.shape[0], step)],
                axis=0,
            )
        aligned = align_probability_columns(probs, self.source_classes, self.target_classes)
        if apply_calibration and self.calibrator is not None:
            aligned = self.calibrator.predict_proba(aligned)
        return validate_probabilities(aligned, num_classes=len(self.target_classes))

    def predict_proba(
        self,
        images: Any,
        apply_calibration: bool = True,
    ) -> np.ndarray:
        """Extract features from RGB patches and return aligned KNN probabilities."""
        features = self.feature_extractor.extract_batch(images)
        return self.predict_proba_from_features(features, apply_calibration=apply_calibration)


class SVMAdapter(BaseEnsembleAdapter):
    """Adapter for SVM sklearn Pipeline (`StandardScaler -> Nystroem -> LinearSVC`)."""

    model_key = "svm"

    def __init__(
        self,
        checkpoint_path: str | Path,
        metadata_path: str | Path | None = None,
        feature_extractor: HandcraftedFeatureExtractorAdapter | None = None,
        target_classes: Sequence[str] = CANONICAL_CLASS_NAMES,
        calibrator: Any = None,
    ) -> None:
        super().__init__(target_classes=target_classes)
        self.checkpoint_path = Path(checkpoint_path)
        self.metadata_path = (
            Path(metadata_path)
            if metadata_path is not None
            else self.checkpoint_path.parent / "metadata.json"
        )
        self.feature_extractor = feature_extractor or HandcraftedFeatureExtractorAdapter()

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            self.pipeline = joblib.load(self.checkpoint_path)
        self.checkpoint_load_seconds = float(time.perf_counter() - t0)
        self.load_warnings = [f"{type(w.message).__name__}: {w.message}" for w in captured]

        self.has_native_predict_proba = bool(hasattr(self.pipeline, "predict_proba"))
        self.source_classes: tuple[str, ...] = tuple(str(c) for c in self.pipeline.classes_)
        self.metadata: dict[str, Any] = (
            json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if self.metadata_path.is_file()
            else {}
        )
        self.calibrator = calibrator

    def decision_function_from_features(self, features: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        """Compute `(N, C)` aligned OvR margins from raw 1,822-d features (no extra scaling)."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self.call_count += 1
        self.sample_count += arr.shape[0]
        if arr.shape[0] == 0:
            return np.empty((0, len(self.target_classes)), dtype=np.float64)
        step = max(1, int(chunk_size))
        if arr.shape[0] <= step:
            margins = self.pipeline.decision_function(arr)
        else:
            margins = np.concatenate(
                [self.pipeline.decision_function(arr[s : s + step]) for s in range(0, arr.shape[0], step)],
                axis=0,
            )
        aligned = align_probability_columns(margins, self.source_classes, self.target_classes)
        if not np.isfinite(aligned).all():
            raise ValueError("SVM decision_function returned NaN or Inf.")
        return aligned

    def predict_raw_from_features(self, features: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        """Return canonical class indices `(N,)` directly from `pipeline.predict()`."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)
        step = max(1, int(chunk_size))
        if arr.shape[0] <= step:
            raw_labels = self.pipeline.predict(arr)
        else:
            raw_labels = np.concatenate(
                [self.pipeline.predict(arr[s : s + step]) for s in range(0, arr.shape[0], step)],
                axis=0,
            )
        return np.array([self.class_to_index[str(lbl)] for lbl in raw_labels], dtype=np.int64)

    def predict_proba_from_features(
        self,
        features: np.ndarray,
        apply_calibration: bool = True,
        allow_uncalibrated_softmax: bool = False,
    ) -> np.ndarray:
        """Return calibrated SVM probabilities from raw features (using Pipeline's own scaler)."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return np.empty((0, len(self.target_classes)), dtype=np.float64)

        if self.has_native_predict_proba and self.calibrator is None:
            self.call_count += 1
            self.sample_count += arr.shape[0]
            probs = self.pipeline.predict_proba(arr)
            aligned = align_probability_columns(probs, self.source_classes, self.target_classes)
            return validate_probabilities(aligned, num_classes=len(self.target_classes))

        margins = self.decision_function_from_features(arr)
        return self.predict_proba_from_margins(
            margins,
            apply_calibration=apply_calibration,
            allow_uncalibrated_softmax=allow_uncalibrated_softmax,
        )

    def predict_proba_from_margins(
        self,
        margins: np.ndarray,
        apply_calibration: bool = True,
        allow_uncalibrated_softmax: bool = False,
    ) -> np.ndarray:
        """Convert aligned SVM decision margins `(N, C)` to probabilities."""
        arr = np.asarray(margins, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return np.empty((0, len(self.target_classes)), dtype=np.float64)
        if apply_calibration and self.calibrator is not None:
            probs = self.calibrator.predict_proba(arr)
            return validate_probabilities(probs, num_classes=len(self.target_classes))
        if not apply_calibration or allow_uncalibrated_softmax:
            shifted = arr - np.max(arr, axis=1, keepdims=True)
            exp_scores = np.exp(shifted)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            return validate_probabilities(probs, num_classes=len(self.target_classes))
        raise RuntimeError(
            "SVM checkpoint does not expose native predict_proba() and no SVMMarginCalibrator "
            "is attached. Fit or load a frozen SVM margin calibrator first."
        )

    def predict_proba(
        self,
        images: Any,
        apply_calibration: bool = True,
        allow_uncalibrated_softmax: bool = False,
    ) -> np.ndarray:
        """Extract features and return calibrated SVM probabilities."""
        features = self.feature_extractor.extract_batch(images)
        return self.predict_proba_from_features(
            features,
            apply_calibration=apply_calibration,
            allow_uncalibrated_softmax=allow_uncalibrated_softmax,
        )


class RFAdapter(BaseEnsembleAdapter):
    """Adapter for Random Forest sklearn Pipeline (`random_forest.joblib`)."""

    model_key = "rf"

    def __init__(
        self,
        checkpoint_path: str | Path,
        metadata_path: str | Path | None = None,
        feature_extractor: HandcraftedFeatureExtractorAdapter | None = None,
        target_classes: Sequence[str] = CANONICAL_CLASS_NAMES,
        calibrator: Any = None,
    ) -> None:
        super().__init__(target_classes=target_classes)
        self.checkpoint_path = Path(checkpoint_path)
        self.metadata_path = (
            Path(metadata_path)
            if metadata_path is not None
            else self.checkpoint_path.parent / "metadata.json"
        )
        self.feature_extractor = feature_extractor or HandcraftedFeatureExtractorAdapter()

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            self.pipeline = joblib.load(self.checkpoint_path)
        self.checkpoint_load_seconds = float(time.perf_counter() - t0)
        self.load_warnings = [f"{type(w.message).__name__}: {w.message}" for w in captured]

        self.source_classes: tuple[str, ...] = tuple(str(c) for c in self.pipeline.classes_)
        self.metadata: dict[str, Any] = (
            json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if self.metadata_path.is_file()
            else {}
        )
        self.calibrator = calibrator

    def predict_proba_from_features(
        self,
        features: np.ndarray,
        apply_calibration: bool = True,
        chunk_size: int = 4096,
    ) -> np.ndarray:
        """Return aligned Random Forest probabilities from raw `(N, 1822)` features."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self.call_count += 1
        self.sample_count += arr.shape[0]
        if arr.shape[0] == 0:
            return np.empty((0, len(self.target_classes)), dtype=np.float64)

        step = max(1, int(chunk_size))
        if arr.shape[0] <= step:
            probs = self.pipeline.predict_proba(arr)
        else:
            probs = np.concatenate(
                [self.pipeline.predict_proba(arr[s : s + step]) for s in range(0, arr.shape[0], step)],
                axis=0,
            )
        aligned = align_probability_columns(probs, self.source_classes, self.target_classes)
        if apply_calibration and self.calibrator is not None:
            aligned = self.calibrator.predict_proba(aligned)
        return validate_probabilities(aligned, num_classes=len(self.target_classes))

    def predict_proba(
        self,
        images: Any,
        apply_calibration: bool = True,
    ) -> np.ndarray:
        """Extract features from RGB patches and return aligned Random Forest probabilities."""
        features = self.feature_extractor.extract_batch(images)
        return self.predict_proba_from_features(features, apply_calibration=apply_calibration)


def load_all_adapters(
    components_config: Mapping[str, Mapping[str, Any]],
    project_root: str | Path,
    device: str | torch.device = "auto",
    target_classes: Sequence[str] = CANONICAL_CLASS_NAMES,
    calibrators: Mapping[str, Any] | None = None,
    feature_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load shared feature extractor + CNN, KNN, SVM, and RF adapters from config."""
    root = Path(project_root).resolve()
    cals = dict(calibrators) if calibrators is not None else {}

    def _resolve(rel_or_abs: str | Path | None) -> Path | None:
        if rel_or_abs is None:
            return None
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (root / p)

    feat_cfg = _resolve(feature_config_path) if feature_config_path else (root / "configs/features.yaml")
    extractor = HandcraftedFeatureExtractorAdapter(feature_config_path=feat_cfg)

    cnn_cfg = components_config["cnn"]
    knn_cfg = components_config["knn"]
    svm_cfg = components_config["svm"]
    rf_cfg = components_config["random_forest"]

    cnn = CNNAdapter(
        checkpoint_path=_resolve(cnn_cfg["checkpoint_path"]),
        metadata_path=_resolve(cnn_cfg.get("metadata_path")),
        device=device,
        target_classes=target_classes,
        calibrator=cals.get("cnn"),
    )
    knn = KNNAdapter(
        checkpoint_path=_resolve(knn_cfg["checkpoint_path"]),
        metadata_path=_resolve(knn_cfg.get("metadata_path")),
        feature_extractor=extractor,
        target_classes=target_classes,
        calibrator=cals.get("knn"),
    )
    svm = SVMAdapter(
        checkpoint_path=_resolve(svm_cfg["checkpoint_path"]),
        metadata_path=_resolve(svm_cfg.get("metadata_path")),
        feature_extractor=extractor,
        target_classes=target_classes,
        calibrator=cals.get("svm"),
    )
    rf = RFAdapter(
        checkpoint_path=_resolve(rf_cfg["checkpoint_path"]),
        metadata_path=_resolve(rf_cfg.get("metadata_path")),
        feature_extractor=extractor,
        target_classes=target_classes,
        calibrator=cals.get("rf"),
    )
    return {
        "feature_extractor": extractor,
        "cnn": cnn,
        "knn": knn,
        "svm": svm,
        "rf": rf,
    }
