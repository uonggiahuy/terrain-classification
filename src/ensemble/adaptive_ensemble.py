"""ROS-2-independent Adaptive Ensemble deployment API with true Early Exit.

Inference pipeline:
    64x64 RGB -> Tier 1: CNNAdapter (predict_logits + optional TemperatureScaler)
              -> Confidence Gate: max(P_cnn) >= threshold[mode]
              -> Early Exit: return CNN prediction immediately (NO feature extraction, NO KNN/SVM/RF)
              -> Fallback: extract 1,822-d HSV+LBP+HOG ONCE -> run active secondary models -> Weighted Soft Voting

In batch mode, only fallback samples undergo feature extraction and secondary
inference, and their fused predictions are scattered back into original indices.

Import-safe: no model loading or data reading on import.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.models.cnn_utils import collect_library_versions, safe_git_sha, save_json_atomic

from .calibration import load_calibration_bundle, save_calibration_bundle
from .model_adapters import (
    CANONICAL_CLASS_NAMES,
    CNNAdapter,
    HandcraftedFeatureExtractorAdapter,
    KNNAdapter,
    RFAdapter,
    SVMAdapter,
    normalize_rgb_batch,
    normalize_rgb_patch,
    resolve_device,
    validate_probabilities,
)
from .weighted_voting import active_secondary_models, validate_weights, weighted_soft_voting


def _to_relative_str(path: str | Path | None, root: Path) -> str | None:
    """Convert paths inside `root` into portable POSIX relative paths."""
    if path is None:
        return None
    p = Path(path)
    resolved = p if not p.is_absolute() else p.resolve()
    if p.is_absolute():
        try:
            return resolved.relative_to(root.resolve()).as_posix()
        except ValueError:
            return str(p)
    return p.as_posix()


class AdaptiveEnsemble:
    """Confidence-based Adaptive Ensemble combining MSR-TerrainCNN with KNN, SVM, and RF."""

    SECONDARY_KEYS: tuple[str, ...] = ("knn", "svm", "rf")

    def __init__(
        self,
        cnn_adapter: CNNAdapter,
        secondary_adapters: Mapping[str, Any],
        weights: Mapping[str, float],
        feature_extractor: HandcraftedFeatureExtractorAdapter | None = None,
        gating_mode: str = "fixed",
        global_threshold: float = 0.90,
        class_thresholds: Mapping[str, float] | None = None,
        use_calibration: bool = True,
        skip_zero_weight_models: bool = True,
        class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.cnn_adapter = cnn_adapter
        self.secondary_adapters = {k: v for k, v in secondary_adapters.items()}
        self.feature_extractor = feature_extractor or getattr(
            next(iter(self.secondary_adapters.values()), None),
            "feature_extractor",
            None,
        ) or HandcraftedFeatureExtractorAdapter()

        self.class_names: tuple[str, ...] = tuple(str(c) for c in class_names)
        self.class_to_index: dict[str, int] = {
            name: idx for idx, name in enumerate(self.class_names)
        }
        self.weights: dict[str, float] = validate_weights(weights)

        valid_modes = ("fixed", "class_dependent", "always_fallback", "always_early_exit")
        if gating_mode not in valid_modes:
            raise ValueError(f"Unsupported gating_mode {gating_mode!r}; expected one of {valid_modes}.")
        self.gating_mode = str(gating_mode)
        self.global_threshold = float(global_threshold)
        default_cls_thr = {name: float(global_threshold) for name in self.class_names}
        if class_thresholds is not None:
            for name in self.class_names:
                if name not in class_thresholds:
                    raise KeyError(f"Missing class threshold for {name!r}.")
                default_cls_thr[name] = float(class_thresholds[name])
        self.class_thresholds: dict[str, float] = default_cls_thr
        self._class_threshold_vector = np.array(
            [self.class_thresholds[c] for c in self.class_names], dtype=np.float64
        )
        self.use_calibration = bool(use_calibration)
        self.skip_zero_weight_models = bool(skip_zero_weight_models)
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        self._saved_model_references: dict[str, Any] | None = None
        self._saved_calibrators: dict[str, Any] = {}

        self.active_secondary_keys: list[str] = active_secondary_models(
            self.weights,
            secondary_names=self.SECONDARY_KEYS,
            skip_zero_weight=self.skip_zero_weight_models,
        )
        for key in self.active_secondary_keys:
            if key not in self.secondary_adapters:
                raise KeyError(
                    f"Secondary adapter {key!r} has non-zero weight ({self.weights[key]}) but was not supplied."
                )

    def reset_counters(self) -> None:
        """Reset instrumentation counters on CNN, feature extractor, and secondary adapters."""
        self.cnn_adapter.reset_counters()
        self.feature_extractor.reset_counters()
        for adapter in self.secondary_adapters.values():
            if hasattr(adapter, "reset_counters"):
                adapter.reset_counters()

    def get_call_counts(self) -> dict[str, int]:
        """Return invocation counts across pipeline components."""
        counts = {
            "cnn": int(getattr(self.cnn_adapter, "call_count", 0)),
            "feature_extractor": int(getattr(self.feature_extractor, "call_count", 0)),
        }
        for key in self.SECONDARY_KEYS:
            adapter = self.secondary_adapters.get(key)
            counts[key] = int(getattr(adapter, "call_count", 0)) if adapter is not None else 0
        return counts

    def _compute_early_exit_mask(self, cnn_probs: np.ndarray) -> np.ndarray:
        """Determine which samples satisfy the Confidence Gate (`confidence >= threshold`)."""
        n = cnn_probs.shape[0]
        if n == 0:
            return np.empty((0,), dtype=bool)
        if self.gating_mode == "always_early_exit":
            return np.ones((n,), dtype=bool)
        if self.gating_mode == "always_fallback":
            return np.zeros((n,), dtype=bool)
        cnn_conf = np.max(cnn_probs, axis=1)
        if self.gating_mode == "fixed":
            return cnn_conf >= self.global_threshold
        # class_dependent: uses CNN predicted class ONLY (never ground truth)
        cnn_pred = np.argmax(cnn_probs, axis=1)
        return cnn_conf >= self._class_threshold_vector[cnn_pred]

    def _run_secondary_on_features(self, features: np.ndarray) -> dict[str, np.ndarray]:
        """Execute active secondary adapters on extracted fallback feature vectors."""
        probs_by_model: dict[str, np.ndarray] = {}
        for key in self.active_secondary_keys:
            adapter = self.secondary_adapters[key]
            if isinstance(adapter, SVMAdapter) or key == "svm":
                probs_by_model[key] = adapter.predict_proba_from_features(
                    features,
                    apply_calibration=self.use_calibration,
                    allow_uncalibrated_softmax=not self.use_calibration,
                )
            else:
                probs_by_model[key] = adapter.predict_proba_from_features(
                    features,
                    apply_calibration=self.use_calibration,
                )
        return probs_by_model

    def predict(self, image: Any) -> dict[str, Any]:
        """Predict one 64x64 RGB patch returning ROS2-friendly adaptive result dictionary."""
        patch = normalize_rgb_patch(image)
        return self.predict_batch([patch])[0]

    def predict_batch_detailed(
        self,
        images: Any,
        cnn_batch_size: int = 256,
    ) -> dict[str, Any]:
        """Run true masked adaptive batch inference, returning arrays + per-sample records."""
        patches = normalize_rgb_batch(images)
        n = len(patches)
        num_classes = len(self.class_names)
        if n == 0:
            return {
                "results": [],
                "final_probs": np.empty((0, num_classes), dtype=np.float64),
                "cnn_probs": np.empty((0, num_classes), dtype=np.float64),
                "early_exit_mask": np.empty((0,), dtype=bool),
                "timings": {},
            }

        # Tier 1: CNN inference ONCE on the full batch
        cnn_logits = self.cnn_adapter.predict_logits(patches, batch_size=cnn_batch_size)
        cnn_probs = self.cnn_adapter.predict_proba_from_logits(
            cnn_logits, apply_calibration=self.use_calibration
        )
        early_exit_mask = self._compute_early_exit_mask(cnn_probs)
        final_probs = cnn_probs.copy()

        fallback_indices = np.flatnonzero(~early_exit_mask)
        if len(fallback_indices) > 0 and self.active_secondary_keys:
            fallback_patches = [patches[int(i)] for i in fallback_indices]
            # Extract handcrafted features ONCE for fallback samples ONLY
            fallback_features = self.feature_extractor.extract_batch(fallback_patches)
            sec_probs = self._run_secondary_on_features(fallback_features)
            fused_fallback = weighted_soft_voting(
                {"cnn": cnn_probs[fallback_indices], **sec_probs},
                self.weights,
                num_classes=num_classes,
            )
            final_probs[fallback_indices] = fused_fallback

        final_probs = validate_probabilities(final_probs, num_classes=num_classes)
        cnn_conf = np.max(cnn_probs, axis=1)
        final_conf = np.max(final_probs, axis=1)
        final_pred = np.argmax(final_probs, axis=1)

        fallback_active = ["cnn", *self.active_secondary_keys]
        results: list[dict[str, Any]] = []
        for i in range(n):
            is_ee = bool(early_exit_mask[i])
            cid = int(final_pred[i])
            results.append({
                "class_id": cid,
                "class_name": self.class_names[cid],
                "probabilities": [float(v) for v in final_probs[i].tolist()],
                "confidence": float(final_conf[i]),
                "cnn_confidence": float(cnn_conf[i]),
                "early_exit": is_ee,
                "active_models": ["cnn"] if is_ee else list(fallback_active),
            })

        return {
            "results": results,
            "final_probs": final_probs,
            "cnn_probs": cnn_probs,
            "early_exit_mask": early_exit_mask,
        }

    def predict_batch(self, images: Any, cnn_batch_size: int = 256) -> list[dict[str, Any]]:
        """Predict a batch of 64x64 RGB patches using true conditional Early Exit."""
        return self.predict_batch_detailed(images, cnn_batch_size=cnn_batch_size)["results"]

    def save(
        self,
        output_dir: str | Path,
        project_root: str | Path | None = None,
        model_references: Mapping[str, Any] | None = None,
        calibration_summary: Mapping[str, Any] | None = None,
        optimization_summary: Mapping[str, Any] | None = None,
        exist_ok: bool = False,
    ) -> Path:
        """Persist self-contained AdaptiveEnsemble configuration & calibration artifacts."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=exist_ok)
        root = Path(project_root).resolve() if project_root is not None else Path.cwd().resolve()

        base_refs = dict(self._saved_model_references) if self._saved_model_references else {}
        refs = dict(model_references) if model_references is not None else {
            "cnn": {
                "architecture_name": self.cnn_adapter.architecture_config.get("name", "msr_terrain_cnn"),
                "checkpoint_path": _to_relative_str(self.cnn_adapter.checkpoint_path, root),
                "metadata_path": _to_relative_str(self.cnn_adapter.metadata_path, root),
                "normalization": self.cnn_adapter.normalization,
            },
            "knn": base_refs.get("knn") if "knn" not in self.secondary_adapters and "knn" in base_refs else {
                "checkpoint_path": _to_relative_str(
                    getattr(self.secondary_adapters.get("knn"), "checkpoint_path", None), root
                ),
                "metadata_path": _to_relative_str(
                    getattr(self.secondary_adapters.get("knn"), "metadata_path", None), root
                ),
                "normalization": getattr(self.secondary_adapters.get("knn"), "normalization", None),
            },
            "svm": base_refs.get("svm") if "svm" not in self.secondary_adapters and "svm" in base_refs else {
                "checkpoint_path": _to_relative_str(
                    getattr(self.secondary_adapters.get("svm"), "checkpoint_path", None), root
                ),
                "metadata_path": _to_relative_str(
                    getattr(self.secondary_adapters.get("svm"), "metadata_path", None), root
                ),
            },
            "rf": base_refs.get("rf") if "rf" not in self.secondary_adapters and "rf" in base_refs else {
                "checkpoint_path": _to_relative_str(
                    getattr(self.secondary_adapters.get("rf"), "checkpoint_path", None), root
                ),
                "metadata_path": _to_relative_str(
                    getattr(self.secondary_adapters.get("rf"), "metadata_path", None), root
                ),
            },
        }

        calibrators = {
            "cnn": self.cnn_adapter.calibrator or self._saved_calibrators.get("cnn"),
            "knn": getattr(self.secondary_adapters.get("knn"), "calibrator", None) or self._saved_calibrators.get("knn"),
            "svm": getattr(self.secondary_adapters.get("svm"), "calibrator", None) or self._saved_calibrators.get("svm"),
            "rf": getattr(self.secondary_adapters.get("rf"), "calibrator", None) or self._saved_calibrators.get("rf"),
        }
        cal_files = save_calibration_bundle(
            calibrators=calibrators,
            summary=calibration_summary or {},
            output_dir=out_dir / "calibration",
        )

        weights_payload = {
            "weights": dict(self.weights),
            "skip_zero_weight_models": bool(self.skip_zero_weight_models),
            "active_secondary_models": list(self.active_secondary_keys),
        }
        thresholds_payload = {
            "gating_mode": self.gating_mode,
            "global_threshold": float(self.global_threshold),
            "class_thresholds": dict(self.class_thresholds),
            "gate_rule": "early_exit if cnn_confidence >= threshold else fallback",
            "gate_uses_predicted_class_only": True,
        }
        ensemble_config = {
            "schema_version": 2,
            "run_id": out_dir.name,
            "method": f"adaptive_{self.gating_mode}_weighted_soft_voting",
            "class_names": list(self.class_names),
            "class_to_index": dict(self.class_to_index),
            "use_calibration": bool(self.use_calibration),
            "gating_mode": self.gating_mode,
            "global_threshold": float(self.global_threshold),
            "class_thresholds": dict(self.class_thresholds),
            "weights": dict(self.weights),
            "skip_zero_weight_models": bool(self.skip_zero_weight_models),
            "calibration_dir": "calibration",
            "calibration_files": cal_files,
            "model_references_file": "model_references.json",
            "fusion_weights_file": "fusion_weights.json",
            "confidence_thresholds_file": "confidence_thresholds.json",
        }
        metadata = {
            **self.metadata,
            "run_id": out_dir.name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_sha": safe_git_sha(root),
            "class_names": list(self.class_names),
            "class_to_index": dict(self.class_to_index),
            "package_versions": collect_library_versions(),
            "optimization_summary": dict(optimization_summary) if optimization_summary else {},
        }

        save_json_atomic(out_dir / "model_references.json", refs)
        save_json_atomic(out_dir / "fusion_weights.json", weights_payload)
        save_json_atomic(out_dir / "confidence_thresholds.json", thresholds_payload)
        save_json_atomic(out_dir / "ensemble_config.json", ensemble_config)
        save_json_atomic(out_dir / "metadata.json", metadata)
        return out_dir / "ensemble_config.json"

    @classmethod
    def load(
        cls,
        config_path: str | Path,
        project_root: str | Path | None = None,
        device: str | torch.device = "auto",
        load_inactive: bool = False,
    ) -> AdaptiveEnsemble:
        """Load a saved AdaptiveEnsemble directory or `ensemble_config.json` ready for inference."""
        p = Path(config_path)
        cfg_file = p / "ensemble_config.json" if p.is_dir() else p
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Ensemble config not found: {cfg_file}")
        artifact_dir = cfg_file.parent
        root = Path(project_root).resolve() if project_root is not None else (
            next(
                (parent for parent in (artifact_dir, *artifact_dir.parents) if (parent / "AGENTS.md").is_file()),
                Path.cwd().resolve(),
            )
        )

        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        refs = json.loads((artifact_dir / cfg.get("model_references_file", "model_references.json")).read_text(encoding="utf-8"))
        weights_doc = json.loads((artifact_dir / cfg.get("fusion_weights_file", "fusion_weights.json")).read_text(encoding="utf-8"))
        thr_doc = json.loads((artifact_dir / cfg.get("confidence_thresholds_file", "confidence_thresholds.json")).read_text(encoding="utf-8"))
        meta_path = artifact_dir / "metadata.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        cal_dir = artifact_dir / cfg.get("calibration_dir", "calibration")
        calibrators = load_calibration_bundle(cal_dir) if cal_dir.is_dir() else {}

        def _resolve_ref(val: str | None) -> Path | None:
            if val is None:
                return None
            rp = Path(val)
            return rp if rp.is_absolute() else (root / rp)

        target_classes = tuple(cfg["class_names"])
        feat_cfg_path = root / "configs/features.yaml"
        extractor = HandcraftedFeatureExtractorAdapter(
            feature_config_path=feat_cfg_path if feat_cfg_path.is_file() else None
        )

        weights = dict(weights_doc["weights"])
        skip_zero = bool(weights_doc.get("skip_zero_weight_models", cfg.get("skip_zero_weight_models", True)))
        resolved_device = resolve_device(device)

        cnn_ref = refs["cnn"]
        cnn_adapter = CNNAdapter(
            checkpoint_path=_resolve_ref(cnn_ref["checkpoint_path"]),
            metadata_path=_resolve_ref(cnn_ref.get("metadata_path")),
            device=resolved_device,
            target_classes=target_classes,
            calibrator=calibrators.get("cnn"),
        )

        secondary: dict[str, Any] = {}
        active_sec = set(
            active_secondary_models(weights, secondary_names=cls.SECONDARY_KEYS, skip_zero_weight=skip_zero)
        )
        for sec_key, adapter_cls in (("knn", KNNAdapter), ("svm", SVMAdapter), ("rf", RFAdapter)):
            ref = refs.get(sec_key)
            if ref is None or ref.get("checkpoint_path") is None:
                continue
            ckpt_p = _resolve_ref(ref["checkpoint_path"])
            if sec_key in active_sec or (load_inactive and ckpt_p is not None and ckpt_p.is_file()):
                secondary[sec_key] = adapter_cls(
                    checkpoint_path=ckpt_p,
                    metadata_path=_resolve_ref(ref.get("metadata_path")),
                    feature_extractor=extractor,
                    target_classes=target_classes,
                    calibrator=calibrators.get(sec_key),
                )

        inst = cls(
            cnn_adapter=cnn_adapter,
            secondary_adapters=secondary,
            weights=weights,
            feature_extractor=extractor,
            gating_mode=str(thr_doc.get("gating_mode", cfg.get("gating_mode", "fixed"))),
            global_threshold=float(thr_doc.get("global_threshold", cfg.get("global_threshold", 0.9))),
            class_thresholds=thr_doc.get("class_thresholds", cfg.get("class_thresholds")),
            use_calibration=bool(cfg.get("use_calibration", True)),
            skip_zero_weight_models=skip_zero,
            class_names=target_classes,
            metadata=metadata,
        )
        inst._saved_model_references = dict(refs)
        inst._saved_calibrators = dict(calibrators)
        return inst
