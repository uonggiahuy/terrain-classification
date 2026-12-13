"""Unified checkpoint loader and package-root resolver for deployed terrain models.

Resolves relative checkpoint and ensemble config paths from ``package_root`` (never
relying on ``Path.cwd()``) and validates locked ``ENS03_class_balanced`` artifacts
without training, refitting calibrators, or loading inactive KNN weights inside the
Adaptive Ensemble.

Import-safe: no checkpoints, datasets, or CUDA contexts are loaded on import.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

CANONICAL_CLASS_NAMES: tuple[str, ...] = ("grass", "gravel", "hard_surface", "mulch")
CANONICAL_CLASS_TO_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(CANONICAL_CLASS_NAMES)
}
CANONICAL_INDEX_TO_CLASS: dict[int, str] = {
    idx: name for idx, name in enumerate(CANONICAL_CLASS_NAMES)
}

SUPPORTED_MODEL_NAMES: tuple[str, ...] = (
    "knn",
    "svm",
    "random_forest",
    "cnn",
    "adaptive_ensemble",
)
MODEL_NAME_ALIASES: dict[str, str] = {
    "rf": "random_forest",
}

CANONICAL_WEIGHTS_LOCKED: dict[str, float] = {
    "cnn": 0.41,
    "knn": 0.0,
    "svm": 0.48,
    "rf": 0.11,
}
CANONICAL_THRESHOLDS_LOCKED: dict[str, float] = {
    "grass": 0.50,
    "gravel": 0.80,
    "hard_surface": 0.80,
    "mulch": 0.50,
}
LOCKED_CNN_TEMPERATURE: float = 1.3414918799959246

DEFAULT_ARTIFACT_PATHS: dict[str, dict[str, str | None]] = {
    "feature_config": {
        "path": "configs/features.yaml",
    },
    "knn": {
        "checkpoint_path": "checkpoints/knn/best_knn.joblib",
        "metadata_path": None,
    },
    "svm": {
        "checkpoint_path": "checkpoints/svm/svm_20261211-122001/svm.joblib",
        "metadata_path": "checkpoints/svm/svm_20261211-122001/metadata.json",
        "calibrator_path": "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/svm_calibrator.joblib",
    },
    "random_forest": {
        "checkpoint_path": "checkpoints/random_forest/random_forest_20261211-132821/random_forest.joblib",
        "metadata_path": "checkpoints/random_forest/random_forest_20261211-132821/metadata.json",
    },
    "cnn": {
        "checkpoint_path": (
            "checkpoints/cnn/rugd_hard_surface_data/"
            "EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/best_model.pth"
        ),
        "metadata_path": (
            "checkpoints/cnn/rugd_hard_surface_data/"
            "EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/metadata.json"
        ),
    },
    "adaptive_ensemble": {
        "ensemble_config_path": (
            "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/ensemble_config.json"
        ),
    },
}


def normalize_model_name(model_name: str) -> str:
    """Validate and canonicalize a supported terrain model identifier."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            f"model_name must be a non-empty string, expected one of {SUPPORTED_MODEL_NAMES}."
        )
    key = model_name.strip().lower()
    key = MODEL_NAME_ALIASES.get(key, key)
    if key not in SUPPORTED_MODEL_NAMES:
        raise ValueError(
            f"Unsupported model_name {model_name!r}. Supported models: {SUPPORTED_MODEL_NAMES}."
        )
    return key


def resolve_package_root(package_root: str | Path | None = None) -> Path:
    """Resolve the repository or standalone deployment root without depending on cwd."""
    if package_root is not None:
        root = Path(package_root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"package_root does not exist or is not a directory: {root}")
        return root

    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "checkpoints").is_dir():
        return candidate

    for parent in Path(__file__).resolve().parents:
        if (parent / "checkpoints").is_dir():
            return parent
    return candidate


def _resolve_artifact_path(
    root: Path,
    default_rel: str | None,
    override_value: str | Path | None = None,
) -> Path | None:
    """Resolve an artifact override or default relative path against package root."""
    val = override_value if override_value is not None else default_rel
    if val is None:
        return None
    p = Path(val)
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def _validate_locked_ensemble(ensemble: Any) -> None:
    """Verify that loaded AdaptiveEnsemble matches locked ENS03_class_balanced config."""
    if tuple(ensemble.class_names) != CANONICAL_CLASS_NAMES:
        raise ValueError(
            f"Ensemble class_names mismatch: expected {CANONICAL_CLASS_NAMES}, got {ensemble.class_names}"
        )
    if ensemble.gating_mode != "class_dependent":
        raise ValueError(
            f"Expected locked gating_mode='class_dependent', got {ensemble.gating_mode!r}"
        )
    if not ensemble.use_calibration or not ensemble.skip_zero_weight_models:
        raise ValueError(
            "Locked Adaptive Ensemble requires use_calibration=True and skip_zero_weight_models=True."
        )
    for k, exp_w in CANONICAL_WEIGHTS_LOCKED.items():
        actual_w = float(ensemble.weights.get(k, -1.0))
        if abs(actual_w - exp_w) > 1e-6:
            raise ValueError(f"Locked fusion weight mismatch for {k}: {actual_w} != {exp_w}")
    for c, exp_thr in CANONICAL_THRESHOLDS_LOCKED.items():
        actual_thr = float(ensemble.class_thresholds.get(c, -1.0))
        if abs(actual_thr - exp_thr) > 1e-6:
            raise ValueError(f"Locked threshold mismatch for {c}: {actual_thr} != {exp_thr}")
    if "knn" in ensemble.secondary_adapters:
        raise RuntimeError(
            "KNN must NOT be loaded in Final Adaptive Ensemble (w_knn=0.00, load_inactive=False)."
        )
    cnn_cal = getattr(ensemble.cnn_adapter, "calibrator", None)
    if cnn_cal is None or abs(float(cnn_cal.temperature) - LOCKED_CNN_TEMPERATURE) > 1e-6:
        raise ValueError("Locked CNN TemperatureScaler T mismatch or missing.")


def load_terrain_model(
    model_name: str = "adaptive_ensemble",
    device: str = "auto",
    package_root: str | Path | None = None,
    checkpoint_overrides: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Load one of the five supported inference models and return a structured handle."""
    from src.ensemble.adaptive_ensemble import AdaptiveEnsemble
    from src.ensemble.calibration import SVMMarginCalibrator
    from src.ensemble.model_adapters import (
        CNNAdapter,
        HandcraftedFeatureExtractorAdapter,
        KNNAdapter,
        RFAdapter,
        SVMAdapter,
        resolve_device,
    )

    canonical_name = normalize_model_name(model_name)
    root = resolve_package_root(package_root)
    overrides = dict(checkpoint_overrides) if checkpoint_overrides is not None else {}

    feat_cfg = _resolve_artifact_path(
        root,
        DEFAULT_ARTIFACT_PATHS["feature_config"]["path"],
        overrides.get("feature_config"),
    )
    resolved_feat_cfg = feat_cfg if (feat_cfg is not None and feat_cfg.is_file()) else None
    resolved_dev = resolve_device(device)

    if canonical_name == "knn":
        ckpt_path = _resolve_artifact_path(
            root,
            DEFAULT_ARTIFACT_PATHS["knn"]["checkpoint_path"],
            overrides.get("checkpoint_path"),
        )
        assert ckpt_path is not None
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"KNN checkpoint not found at {ckpt_path}. If you are running the Lightweight "
                "Adaptive Package (which omits best_knn.joblib ~712.8 MB because Adaptive Ensemble "
                "has w_knn=0.00), use model_name='adaptive_ensemble', 'cnn', 'svm', or "
                "'random_forest', or extract the Full Evaluation Package."
            )
        extractor = HandcraftedFeatureExtractorAdapter(feature_config_path=resolved_feat_cfg)
        adapter = KNNAdapter(
            checkpoint_path=ckpt_path,
            metadata_path=_resolve_artifact_path(
                root, DEFAULT_ARTIFACT_PATHS["knn"]["metadata_path"], overrides.get("metadata_path")
            ),
            feature_extractor=extractor,
            target_classes=CANONICAL_CLASS_NAMES,
            calibrator=None,
        )
        return {
            "model_name": canonical_name,
            "package_root": root,
            "device": resolved_dev,
            "adapter": adapter,
            "feature_extractor": extractor,
            "artifact_paths": {"checkpoint_path": str(ckpt_path)},
        }

    if canonical_name == "svm":
        ckpt_path = _resolve_artifact_path(
            root,
            DEFAULT_ARTIFACT_PATHS["svm"]["checkpoint_path"],
            overrides.get("checkpoint_path"),
        )
        meta_path = _resolve_artifact_path(
            root,
            DEFAULT_ARTIFACT_PATHS["svm"]["metadata_path"],
            overrides.get("metadata_path"),
        )
        cal_path = _resolve_artifact_path(
            root,
            DEFAULT_ARTIFACT_PATHS["svm"]["calibrator_path"],
            overrides.get("calibrator_path"),
        )
        assert ckpt_path is not None and cal_path is not None
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"SVM checkpoint not found at {ckpt_path}.")
        if not cal_path.is_file():
            raise FileNotFoundError(f"SVM calibrator not found at {cal_path}.")
        extractor = HandcraftedFeatureExtractorAdapter(feature_config_path=resolved_feat_cfg)
        svm_calibrator = SVMMarginCalibrator.load(cal_path)
        adapter = SVMAdapter(
            checkpoint_path=ckpt_path,
            metadata_path=meta_path,
            feature_extractor=extractor,
            target_classes=CANONICAL_CLASS_NAMES,
            calibrator=svm_calibrator,
        )
        return {
            "model_name": canonical_name,
            "package_root": root,
            "device": resolved_dev,
            "adapter": adapter,
            "feature_extractor": extractor,
            "artifact_paths": {
                "checkpoint_path": str(ckpt_path),
                "metadata_path": str(meta_path) if meta_path is not None else None,
                "calibrator_path": str(cal_path),
            },
        }

    if canonical_name == "random_forest":
        ckpt_path = _resolve_artifact_path(
            root,
            DEFAULT_ARTIFACT_PATHS["random_forest"]["checkpoint_path"],
            overrides.get("checkpoint_path"),
        )
        meta_path = _resolve_artifact_path(
            root,
            DEFAULT_ARTIFACT_PATHS["random_forest"]["metadata_path"],
            overrides.get("metadata_path"),
        )
        assert ckpt_path is not None
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Random Forest checkpoint not found at {ckpt_path}.")
        extractor = HandcraftedFeatureExtractorAdapter(feature_config_path=resolved_feat_cfg)
        adapter = RFAdapter(
            checkpoint_path=ckpt_path,
            metadata_path=meta_path,
            feature_extractor=extractor,
            target_classes=CANONICAL_CLASS_NAMES,
            calibrator=None,
        )
        return {
            "model_name": canonical_name,
            "package_root": root,
            "device": resolved_dev,
            "adapter": adapter,
            "feature_extractor": extractor,
            "artifact_paths": {
                "checkpoint_path": str(ckpt_path),
                "metadata_path": str(meta_path) if meta_path is not None else None,
            },
        }

    if canonical_name == "cnn":
        ckpt_path = _resolve_artifact_path(
            root,
            DEFAULT_ARTIFACT_PATHS["cnn"]["checkpoint_path"],
            overrides.get("checkpoint_path"),
        )
        meta_path = _resolve_artifact_path(
            root,
            DEFAULT_ARTIFACT_PATHS["cnn"]["metadata_path"],
            overrides.get("metadata_path"),
        )
        assert ckpt_path is not None
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"MSR-TerrainCNN EXP06 checkpoint not found at {ckpt_path}.")
        adapter = CNNAdapter(
            checkpoint_path=ckpt_path,
            metadata_path=meta_path,
            device=resolved_dev,
            target_classes=CANONICAL_CLASS_NAMES,
            calibrator=None,
        )
        return {
            "model_name": canonical_name,
            "package_root": root,
            "device": adapter.device,
            "adapter": adapter,
            "feature_extractor": None,
            "artifact_paths": {
                "checkpoint_path": str(ckpt_path),
                "metadata_path": str(meta_path) if meta_path is not None else None,
            },
        }

    # adaptive_ensemble (ENS03_class_balanced)
    ens_cfg_path = _resolve_artifact_path(
        root,
        DEFAULT_ARTIFACT_PATHS["adaptive_ensemble"]["ensemble_config_path"],
        overrides.get("ensemble_config_path"),
    )
    assert ens_cfg_path is not None
    if not ens_cfg_path.is_file():
        raise FileNotFoundError(f"Locked Adaptive Ensemble config not found at {ens_cfg_path}.")
    ensemble = AdaptiveEnsemble.load(
        ens_cfg_path,
        project_root=root,
        device=resolved_dev,
        load_inactive=False,
    )
    _validate_locked_ensemble(ensemble)
    return {
        "model_name": canonical_name,
        "package_root": root,
        "device": ensemble.cnn_adapter.device,
        "ensemble": ensemble,
        "feature_extractor": ensemble.feature_extractor,
        "artifact_paths": {
            "ensemble_config_path": str(ens_cfg_path),
            "cnn_checkpoint_path": str(ensemble.cnn_adapter.checkpoint_path),
            "svm_checkpoint_path": str(ensemble.secondary_adapters["svm"].checkpoint_path),
            "rf_checkpoint_path": str(ensemble.secondary_adapters["rf"].checkpoint_path),
        },
    }


__all__ = [
    "CANONICAL_CLASS_NAMES",
    "CANONICAL_CLASS_TO_INDEX",
    "CANONICAL_INDEX_TO_CLASS",
    "CANONICAL_THRESHOLDS_LOCKED",
    "CANONICAL_WEIGHTS_LOCKED",
    "DEFAULT_ARTIFACT_PATHS",
    "LOCKED_CNN_TEMPERATURE",
    "SUPPORTED_MODEL_NAMES",
    "load_terrain_model",
    "normalize_model_name",
    "resolve_package_root",
]
