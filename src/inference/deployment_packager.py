"""Build self-contained `terrain_deployment/` package, sample validation data, and zip archives.

Packages the 5 deployed terrain classifiers (KNN, SVM, Random Forest, MSR-TerrainCNN
EXP06, and locked Final Adaptive Ensemble ENS03_class_balanced) along with minimal
inference source code, locked calibration artifacts, real Validation smoke-test
samples, checksums, and both Full Evaluation and Lightweight Adaptive archives.

Import-safe: no filesystem writes or model loads occur on module import.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
from pathlib import Path
import platform
import shutil
import sys
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from .model_loader import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    CANONICAL_THRESHOLDS_LOCKED,
    CANONICAL_WEIGHTS_LOCKED,
    LOCKED_CNN_TEMPERATURE,
    SUPPORTED_MODEL_NAMES,
    resolve_package_root,
)
from .predictor import TerrainClassifier

MINIMAL_CNN_UTILS_CODE = '''"""Minimal inference-safe utilities retained for self-contained deployment."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
from typing import Any


def safe_git_sha(project_root: Path) -> str | None:
    """Return current Git commit SHA or None if git metadata is absent."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect_library_versions() -> dict[str, str]:
    """Collect installed versions of runtime inference libraries."""
    packages = (
        "numpy",
        "pandas",
        "Pillow",
        "scikit-learn",
        "scikit-image",
        "scipy",
        "joblib",
        "torch",
        "torchvision",
        "PyYAML",
    )
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def save_json_atomic(path: str | Path, payload: Any) -> None:
    """Atomically write JSON with fsync and temp-file cleanup on failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
'''

MINIMAL_ENSEMBLE_INIT_CODE = '''"""Minimal inference-only ensemble exports for self-contained deployment."""

from .adaptive_ensemble import AdaptiveEnsemble
from .calibration import (
    ProbabilityCalibrator,
    SVMMarginCalibrator,
    TemperatureScaler,
    load_calibration_bundle,
    save_calibration_bundle,
    stable_softmax,
)
from .model_adapters import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    CANONICAL_INDEX_TO_CLASS,
    BaseEnsembleAdapter,
    CNNAdapter,
    HandcraftedFeatureExtractorAdapter,
    KNNAdapter,
    RFAdapter,
    SVMAdapter,
    align_probability_columns,
    l2_normalize_per_block,
    normalize_rgb_batch,
    normalize_rgb_patch,
    resolve_device,
    validate_probabilities,
)
from .weighted_voting import active_secondary_models, validate_weights, weighted_soft_voting

__all__ = [
    "AdaptiveEnsemble",
    "BaseEnsembleAdapter",
    "CANONICAL_CLASS_NAMES",
    "CANONICAL_CLASS_TO_INDEX",
    "CANONICAL_INDEX_TO_CLASS",
    "CNNAdapter",
    "HandcraftedFeatureExtractorAdapter",
    "KNNAdapter",
    "ProbabilityCalibrator",
    "RFAdapter",
    "SVMAdapter",
    "SVMMarginCalibrator",
    "TemperatureScaler",
    "active_secondary_models",
    "align_probability_columns",
    "l2_normalize_per_block",
    "load_calibration_bundle",
    "normalize_rgb_batch",
    "normalize_rgb_patch",
    "save_calibration_bundle",
    "resolve_device",
    "stable_softmax",
    "validate_probabilities",
    "validate_weights",
    "weighted_soft_voting",
]
'''

DEPLOY_INFERENCE_INIT_CODE = '''"""Top-level deployment import shim enabling ``from inference import TerrainClassifier``.

Prepends the standalone ``terrain_deployment`` root to ``sys.path`` so internal
``src.*`` modules (and unpickled calibrators/pipelines) resolve cleanly even when
invoked from an unrelated working directory or a ROS 2 workspace with its own ``src/``.
"""

from __future__ import annotations

from pathlib import Path
import sys

_DEPLOY_ROOT = str(Path(__file__).resolve().parents[1])
if _DEPLOY_ROOT not in sys.path:
    sys.path.insert(0, _DEPLOY_ROOT)

from src.inference import (  # noqa: E402
    BasePatchPredictor,
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    CANONICAL_INDEX_TO_CLASS,
    ClassMappingContract,
    EXPECTED_PATCH_SHAPE,
    PredictionResult,
    REQUIRED_OUTPUT_COLUMNS,
    SUPPORTED_MODEL_NAMES,
    TerrainClassifier,
    load_terrain_model,
    resolve_package_root,
    run_batch_inference,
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
'''

PYPROJECT_TOML_CODE = '''[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "terrain-classification-deployment"
version = "1.0.0"
description = "Self-contained terrain patch inference package (KNN, SVM, RF, MSR-TerrainCNN, Adaptive Ensemble)."
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "numpy>=2.0",
    "pandas>=2.0",
    "Pillow>=10.0",
    "PyYAML>=6.0",
    "joblib>=1.4",
    "scikit-learn>=1.6",
    "scikit-image>=0.24",
    "scipy>=1.13",
    "torch>=2.2",
    "torchvision>=0.17",
]

[tool.setuptools.packages.find]
where = ["."]
include = ["inference*", "src*"]
'''

DEMO_INFER_CODE = '''"""Standalone demo script for single-patch and batch RGB terrain inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from inference import SUPPORTED_MODEL_NAMES, TerrainClassifier  # noqa: E402


def _load_sample_patches(sample_dir: Path) -> tuple[list[Path], list[np.ndarray]]:
    paths = sorted(sample_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No sample PNG patches found in {sample_dir}")
    patches: list[np.ndarray] = []
    for p in paths:
        with Image.open(p) as img:
            patches.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
    return paths, patches


def main() -> int:
    parser = argparse.ArgumentParser(description="Demo unified TerrainClassifier inference.")
    parser.add_argument(
        "--model",
        type=str,
        default="adaptive_ensemble",
        choices=list(SUPPORTED_MODEL_NAMES),
        help="Model to run unless --all-models is set.",
    )
    parser.add_argument("--all-models", action="store_true", help="Run demo across all 5 models.")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    parser.add_argument(
        "--sample-dir",
        type=str,
        default=str(_ROOT / "sample_data" / "patches"),
        help="Directory with 64x64 RGB patches.",
    )
    args = parser.parse_args()

    paths, patches = _load_sample_patches(Path(args.sample_dir))
    models = list(SUPPORTED_MODEL_NAMES) if args.all_models else [args.model]

    for model_name in models:
        print("=" * 72)
        try:
            clf = TerrainClassifier(model_name=model_name, device=args.device)
        except FileNotFoundError as exc:
            print(f"[SKIP] {model_name}: {exc}")
            continue
        info = clf.get_model_info()
        print(f"Model: {info['model_name']} | Device: {info['device']}")
        single_out = clf.predict(patches[0], metadata={"sample_path": paths[0].name})
        print("Single-patch output [sample 0]:", json.dumps(single_out, indent=2))
        batch_out = clf.predict_batch(patches)
        ee_count = sum(1 for r in batch_out if r["early_exit"] is True)
        fb_count = sum(1 for r in batch_out if r["early_exit"] is False)
        print(
            f"Batch N={len(batch_out)}: early_exit={ee_count}, fallback={fb_count}, "
            f"call_counts={clf.get_call_counts()}"
        )
        for p, res in zip(paths[:4], batch_out[:4]):
            print(
                f"  - {p.name}: pred={res['class_name']} (id={res['class_id']}) "
                f"conf={res['confidence']:.4f} ee={res['early_exit']} "
                f"active={res['active_models']} latency_ms={res['latency_ms']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

BATCH_INFER_CODE = '''"""Standalone CLI wrapper for folder or manifest CSV batch terrain inference."""

from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.inference.batch_runner import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
'''

SMOKE_TEST_CODE = '''"""Self-contained smoke test verifying dependencies, 5 models, Early Exit, and metadata."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image
import torch

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from inference import (  # noqa: E402
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    SUPPORTED_MODEL_NAMES,
    TerrainClassifier,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone verification for terrain_deployment.")
    parser.add_argument(
        "--lightweight",
        action="store_true",
        help="Expect Lightweight Adaptive Package (KNN checkpoint intentionally absent).",
    )
    parser.add_argument("--skip-sha256", action="store_true", help="Skip SHA256SUMS.txt file check.")
    args = parser.parse_args()

    print(f"[INFO] Package root: {_ROOT}")
    print(f"[INFO] Current working directory: {Path.cwd()}")

    # 1. Dependency checks
    for pkg in ("numpy", "pandas", "PIL", "yaml", "joblib", "sklearn", "skimage", "scipy", "torch", "torchvision"):
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", "unknown")
        print(f"  [DEP] {pkg}: {ver}")

    # 2. Package checksum verification
    sums_path = _ROOT / "SHA256SUMS.txt"
    if not args.skip_sha256:
        assert sums_path.is_file(), f"Missing checksum manifest: {sums_path}"
        verified_count = 0
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp_hash, rel_path = line.split("  ", 1)
            target = _ROOT / rel_path
            assert target.is_file(), f"Missing packaged file: {rel_path}"
            actual_hash = _sha256(target)
            assert actual_hash == exp_hash, f"Checksum mismatch for {rel_path}: {actual_hash} != {exp_hash}"
            verified_count += 1
        print(f"[PASS] SHA-256 checksums verified ({verified_count} files)")

    # 3. Class mapping contract
    assert tuple(CANONICAL_CLASS_NAMES) == ("grass", "gravel", "hard_surface", "mulch")
    assert dict(CANONICAL_CLASS_TO_INDEX) == {"grass": 0, "gravel": 1, "hard_surface": 2, "mulch": 3}

    # 4. Load real validation sample patches & expected outputs
    manifest_df = pd.read_csv(_ROOT / "sample_data" / "sample_manifest.csv", keep_default_na=False)
    expected_doc = json.loads((_ROOT / "sample_data" / "expected_predictions.json").read_text(encoding="utf-8"))
    patches: list[np.ndarray] = []
    meta_list: list[dict] = []
    for _, row in manifest_df.iterrows():
        img_path = _ROOT / "sample_data" / row["image_path"]
        with Image.open(img_path) as im:
            patches.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
        meta_list.append({
            "sample_id": row["sample_id"],
            "frame_id": row["frame_id"],
            "timestamp": row["timestamp"],
            "world_x": row["world_x"],
        })
    batch_arr = np.stack(patches, axis=0)
    assert batch_arr.shape == (len(manifest_df), 64, 64, 3) and batch_arr.dtype == np.uint8

    # 5. Input validation guard checks
    ens_clf = TerrainClassifier(model_name="adaptive_ensemble", device="cpu")
    for bad in (
        np.zeros((32, 32, 3), dtype=np.uint8),
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((64, 64, 4), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
    ):
        try:
            ens_clf.predict(bad)
            raise AssertionError(f"Expected ValueError for invalid input shape={bad.shape}, dtype={bad.dtype}")
        except ValueError:
            pass
    try:
        ens_clf.predict(patches[0].tolist())  # type: ignore[arg-type]
        raise AssertionError("Expected TypeError for non-ndarray input")
    except TypeError:
        pass
    print("[PASS] Strict RGB (64, 64, 3) uint8 input validation passed")

    # 6. Verify KNN NOT loaded inside Adaptive Ensemble + Early Exit & Fallback behavior
    assert "knn" not in ens_clf._ensemble.secondary_adapters, "KNN must NOT be loaded in Adaptive Ensemble!"
    expected_ens = expected_doc["models"]["adaptive_ensemble"]
    ee_indices = [i for i, r in enumerate(expected_ens) if r["early_exit"] is True]
    fb_indices = [i for i, r in enumerate(expected_ens) if r["early_exit"] is False]
    assert len(ee_indices) > 0 and len(fb_indices) > 0, "Sample set must cover both Early Exit and Fallback."

    ens_clf.reset_counters()
    ee_out = ens_clf.predict_batch([patches[i] for i in ee_indices])
    ee_counts = ens_clf.get_call_counts()
    assert all(r["early_exit"] is True and r["active_models"] == ["cnn"] for r in ee_out)
    assert ee_counts["feature_extractor_samples"] == 0 and ee_counts["svm"] == 0 and ee_counts["random_forest"] == 0
    assert ee_counts["knn"] == 0

    ens_clf.reset_counters()
    fb_out = ens_clf.predict_batch([patches[i] for i in fb_indices])
    fb_counts = ens_clf.get_call_counts()
    assert all(r["early_exit"] is False and r["active_models"] == ["cnn", "svm", "random_forest"] for r in fb_out)
    assert fb_counts["feature_extractor_samples"] == len(fb_indices)
    assert fb_counts["knn"] == 0
    print(
        f"[PASS] Adaptive Ensemble Early Exit (N={len(ee_indices)}, extractor=0) "
        f"& Fallback (N={len(fb_indices)}, KNN=not loaded) verified"
    )

    # 7. Verify all supported models against expected_predictions.json
    required_keys = {
        "class_id", "class_name", "probabilities", "confidence",
        "active_models", "latency_ms", "early_exit", "cnn_confidence", "metadata",
    }
    for model_name in SUPPORTED_MODEL_NAMES:
        if args.lightweight and model_name == "knn":
            try:
                TerrainClassifier(model_name="knn", device="cpu")
                raise AssertionError("Lightweight package unexpectedly loaded knn")
            except FileNotFoundError as exc:
                assert "Lightweight Adaptive Package" in str(exc)
                print("[PASS] Lightweight package missing-KNN guard raises helpful FileNotFoundError")
                continue

        clf = TerrainClassifier(model_name=model_name, device="cpu")
        single0 = clf.predict(patches[0], metadata=meta_list[0])
        assert set(single0.keys()) == required_keys
        assert single0["metadata"] == meta_list[0]
        batch_res = clf.predict_batch(batch_arr, metadata_list=meta_list)
        assert len(batch_res) == len(patches)

        exp_rows = expected_doc["models"][model_name]
        max_prob_diff = 0.0
        for idx, (pred, exp) in enumerate(zip(batch_res, exp_rows)):
            assert set(pred.keys()) == required_keys
            assert pred["class_id"] == exp["class_id"], f"{model_name}[{idx}] class_id mismatch"
            assert pred["class_name"] == exp["class_name"]
            assert pred["early_exit"] == exp["early_exit"]
            assert pred["active_models"] == exp["active_models"]
            assert pred["metadata"] == meta_list[idx]
            probs = np.asarray(pred["probabilities"], dtype=np.float64)
            assert probs.shape == (4,) and np.isfinite(probs).all() and (probs >= 0.0).all()
            assert abs(float(probs.sum()) - 1.0) < 1e-5
            diff = float(np.max(np.abs(probs - np.asarray(exp["probabilities"], dtype=np.float64))))
            max_prob_diff = max(max_prob_diff, diff)
            assert diff < 1e-5, f"{model_name}[{idx}] prob diff {diff}"
            if idx == 0:
                assert np.allclose(single0["probabilities"], probs, atol=1e-6)
        print(f"[PASS] {model_name} (cpu): {len(batch_res)}/{len(batch_res)} exact match (max_prob_diff={max_prob_diff:.2e})")

    # 8. CUDA check if available
    if torch.cuda.is_available():
        for gpu_model in ("cnn", "adaptive_ensemble"):
            gclf = TerrainClassifier(model_name=gpu_model, device="cuda")
            g_res = gclf.predict_batch(batch_arr)
            exp_rows = expected_doc["models"][gpu_model]
            max_diff = max(
                float(np.max(np.abs(np.asarray(p["probabilities"]) - np.asarray(e["probabilities"]))))
                for p, e in zip(g_res, exp_rows)
            )
            assert all(p["class_id"] == e["class_id"] for p, e in zip(g_res, exp_rows))
            assert max_diff < 2e-4
            print(f"[PASS] {gpu_model} (cuda): match (max_prob_diff={max_diff:.2e})")
    else:
        print("[INFO] CUDA unavailable on this host; GPU check skipped.")

    # 9. Batch manifest script + robotics metadata passthrough test
    with tempfile.TemporaryDirectory() as tmpdir:
        out_csv = Path(tmpdir) / "batch_preds.csv"
        cmd = [
            sys.executable,
            str(_ROOT / "batch_infer.py"),
            "--manifest",
            str(_ROOT / "sample_data" / "sample_manifest.csv"),
            "--output",
            str(out_csv),
            "--model",
            "adaptive_ensemble",
            "--device",
            "cpu",
        ]
        res = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
        out_df = pd.read_csv(out_csv, keep_default_na=False)
        assert len(out_df) == len(manifest_df)
        for col in ("frame_id", "timestamp", "patch_bbox", "camera_pose", "world_x", "world_y", "world_z"):
            assert col in out_df.columns, f"Missing preserved metadata column {col}"
            assert list(out_df[col].astype(str)) == list(manifest_df[col].astype(str))
        print(f"[PASS] batch_infer.py manifest CLI + metadata preservation verified from cwd={tmpdir}")

    print("[PASS] ALL STANDALONE DEPLOYMENT SMOKE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _select_validation_samples(
    repo_root: Path,
    n_per_class: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample 16 real Validation patches covering all 4 classes + EE & Fallback."""
    manifest_path = repo_root / "data/rugd_hard_surface_data/manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Validation manifest required to select sample patches: {manifest_path}")
    df = pd.read_csv(manifest_path, keep_default_na=False)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    if val_df.empty:
        raise ValueError("Validation split in manifest.csv is empty.")

    # Deterministically score a seeded stratified candidate subset from split=="val"
    # so we always include both Early Exit and Fallback patches across terrain classes.
    rng = np.random.default_rng(seed)
    dataset_root = repo_root / "data/rugd_hard_surface_data"
    ens_clf = TerrainClassifier(model_name="adaptive_ensemble", device="auto", package_root=repo_root)

    from PIL import Image

    chosen_rows: list[pd.Series] = []
    for cls_name in CANONICAL_CLASS_NAMES:
        cls_df = val_df.loc[val_df["label"] == cls_name].reset_index(drop=True)
        pool_size = min(200, len(cls_df))
        pool_idx = np.sort(rng.choice(len(cls_df), size=pool_size, replace=False))
        pool_patches: list[np.ndarray] = []
        for idx in pool_idx:
            with Image.open(dataset_root / str(cls_df.loc[int(idx), "patch_path"])) as im:
                pool_patches.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
        preds = ens_clf.predict_batch(pool_patches, cnn_batch_size=128)
        ee_rel = [int(pool_idx[i]) for i, p in enumerate(preds) if p["early_exit"] is True]
        fb_rel = [int(pool_idx[i]) for i, p in enumerate(preds) if p["early_exit"] is False]

        want_fb = min(2 if cls_name in ("gravel", "hard_surface") else 1, len(fb_rel))
        want_ee = min(n_per_class - want_fb, len(ee_rel))
        while want_ee + want_fb < n_per_class and want_ee < len(ee_rel):
            want_ee += 1

        for r_idx in ee_rel[:want_ee]:
            chosen_rows.append(cls_df.loc[r_idx])
        for r_idx in fb_rel[:want_fb]:
            chosen_rows.append(cls_df.loc[r_idx])

    samples: list[dict[str, Any]] = []
    for idx, row in enumerate(chosen_rows):
        rel_src = str(row["patch_path"])
        samples.append({
            "sample_id": f"val_sample_{idx:02d}_{row['label']}",
            "source_path": dataset_root / rel_src,
            "ground_truth_label": str(row["label"]),
            "sequence": str(row["sequence"]),
            "frame_id": str(row["frame"]),
            "timestamp": f"{1700000000.0 + idx * 0.1:.3f}",
            "patch_bbox": f"[{32 + (idx % 4) * 64},{128 + (idx // 4) * 64},64,64]",
            "camera_pose": f"[0.0,0.0,0.45,0.0,0.18,0.0]",
            "world_x": round(1.5 + idx * 0.25, 3),
            "world_y": round(-0.6 + (idx % 5) * 0.3, 3),
            "world_z": 0.0,
        })
    return samples


def _collect_environment_info(repo_root: Path) -> dict[str, Any]:
    """Capture actual tested runtime versions cleanly without mutating packages."""
    packages = (
        "numpy",
        "pandas",
        "Pillow",
        "scikit-learn",
        "scikit-image",
        "scipy",
        "joblib",
        "torch",
        "torchvision",
        "PyYAML",
        "opencv-python",
    )
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = pkg_version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not_installed"
    import torch

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_available_on_pack_host": bool(torch.cuda.is_available()),
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "gpu_name_on_pack_host": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": versions,
        "known_compatibility_notes": [
            (
                "checkpoints/knn/best_knn.joblib was serialized with scikit-learn 1.6.1 and emits "
                "InconsistentVersionWarning under scikit-learn 1.9.1. Standalone KNN passed parity tests, "
                "and Final Adaptive Ensemble avoids this completely by setting w_knn=0.00 and load_inactive=False."
            )
        ],
    }


def write_checksums_and_manifest(
    deploy_dir: Path,
    variant: str,
    env_info: dict[str, Any],
) -> dict[str, Any]:
    """Write `SHA256SUMS.txt` and `package_manifest.json` for a materialized deployment dir."""
    sums_path = deploy_dir / "SHA256SUMS.txt"
    manifest_path = deploy_dir / "package_manifest.json"

    files = sorted(
        p for p in deploy_dir.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "package_manifest.json")
        and "__pycache__" not in p.parts
    )
    lines: list[str] = []
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for f in files:
        rel = f.relative_to(deploy_dir).as_posix()
        size = f.stat().st_size
        sha = _compute_sha256(f)
        total_bytes += size
        lines.append(f"{sha}  {rel}")
        entries.append({"path": rel, "bytes": size, "sha256": sha})

    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "package_name": "terrain_deployment",
        "variant": variant,
        "supported_models": (
            list(SUPPORTED_MODEL_NAMES)
            if variant == "full"
            else ["svm", "random_forest", "cnn", "adaptive_ensemble"]
        ),
        "knn_included": variant == "full",
        "total_files": len(entries),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "locked_ensemble_run": "final_test_adaptive_ens_rugd_hs_v1",
        "locked_configuration": "ENS03_class_balanced",
        "weights": dict(CANONICAL_WEIGHTS_LOCKED),
        "class_thresholds": dict(CANONICAL_THRESHOLDS_LOCKED),
        "cnn_temperature": LOCKED_CNN_TEMPERATURE,
        "class_to_index": dict(CANONICAL_CLASS_TO_INDEX),
        "environment_info": env_info,
        "files": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _build_zip_from_dir(source_dir: Path, zip_path: Path, exclude_rel_paths: set[str] | None = None) -> None:
    """Archive `source_dir` under top-level `terrain_deployment/` inside `zip_path`."""
    excludes = exclude_rel_paths or set()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(source_dir.rglob("*")):
            if p.is_dir() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(source_dir).as_posix()
            if rel in excludes:
                continue
            zf.write(p, arcname=f"terrain_deployment/{rel}")


def build_deployment_package(
    repo_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    build_zips: bool = True,
) -> dict[str, Any]:
    """Assemble self-contained `terrain_deployment/` and optional Full + Lightweight zip archives."""
    root = resolve_package_root(repo_root)
    deploy_dir = Path(output_dir).resolve() if output_dir is not None else (root / "terrain_deployment")
    if deploy_dir.exists():
        shutil.rmtree(deploy_dir)
    deploy_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy minimal inference source modules
    (deploy_dir / "src").mkdir(parents=True, exist_ok=True)
    (deploy_dir / "src/__init__.py").write_text(
        '"""Self-contained terrain classification inference package."""\n', encoding="utf-8"
    )

    for rel in (
        "src/features/__init__.py",
        "src/features/color_histogram.py",
        "src/features/lbp.py",
        "src/features/hog.py",
        "src/features/feature_extractor.py",
        "src/models/__init__.py",
        "src/models/cnn.py",
        "src/ensemble/model_adapters.py",
        "src/ensemble/calibration.py",
        "src/ensemble/weighted_voting.py",
        "src/ensemble/adaptive_ensemble.py",
        "src/inference/__init__.py",
        "src/inference/patch_predictor.py",
        "src/inference/model_loader.py",
        "src/inference/predictor.py",
        "src/inference/batch_runner.py",
    ):
        dst = deploy_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)

    (deploy_dir / "src/models/cnn_utils.py").write_text(MINIMAL_CNN_UTILS_CODE, encoding="utf-8")
    (deploy_dir / "src/ensemble/__init__.py").write_text(MINIMAL_ENSEMBLE_INIT_CODE, encoding="utf-8")

    # 2. Configs
    (deploy_dir / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "configs/features.yaml", deploy_dir / "configs/features.yaml")
    (deploy_dir / "configs/class_mapping.json").write_text(
        json.dumps(
            {
                "class_names": list(CANONICAL_CLASS_NAMES),
                "class_to_index": dict(CANONICAL_CLASS_TO_INDEX),
                "index_to_class": {str(v): k for k, v in CANONICAL_CLASS_TO_INDEX.items()},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. Locked checkpoints & calibration artifacts (preserving exact relative paths)
    copy_files = [
        "checkpoints/cnn/rugd_hard_surface_data/EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/best_model.pth",
        "checkpoints/cnn/rugd_hard_surface_data/EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/metadata.json",
        "checkpoints/svm/svm_20261211-122001/svm.joblib",
        "checkpoints/svm/svm_20261211-122001/metadata.json",
        "checkpoints/random_forest/random_forest_20261211-132821/random_forest.joblib",
        "checkpoints/random_forest/random_forest_20261211-132821/metadata.json",
        "checkpoints/knn/best_knn.joblib",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/ensemble_config.json",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/fusion_weights.json",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/confidence_thresholds.json",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/model_references.json",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/metadata.json",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/lock_manifest_checksums.json",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/cnn_temperature.json",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/svm_calibrator.joblib",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/rf_calibrator.joblib",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/knn_calibrator.joblib",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/calibration_summary.json",
    ]
    for rel in copy_files:
        dst = deploy_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)

    # 4. Top-level inference shim, packaging config, and entrypoint scripts
    (deploy_dir / "inference").mkdir(parents=True, exist_ok=True)
    (deploy_dir / "inference/__init__.py").write_text(DEPLOY_INFERENCE_INIT_CODE, encoding="utf-8")
    (deploy_dir / "pyproject.toml").write_text(PYPROJECT_TOML_CODE, encoding="utf-8")
    (deploy_dir / "demo_infer.py").write_text(DEMO_INFER_CODE, encoding="utf-8")
    (deploy_dir / "batch_infer.py").write_text(BATCH_INFER_CODE, encoding="utf-8")
    (deploy_dir / "smoke_test.py").write_text(SMOKE_TEST_CODE, encoding="utf-8")

    env_info = _collect_environment_info(root)
    (deploy_dir / "environment_info.json").write_text(json.dumps(env_info, indent=2) + "\n", encoding="utf-8")
    reqs = [
        f"# Exact versions verified on packaging host (Python {env_info['python_version']})",
        f"numpy=={env_info['packages']['numpy']}",
        f"pandas=={env_info['packages']['pandas']}",
        f"Pillow=={env_info['packages']['Pillow']}",
        f"PyYAML=={env_info['packages']['PyYAML']}",
        f"joblib=={env_info['packages']['joblib']}",
        f"scikit-learn=={env_info['packages']['scikit-learn']}",
        f"scikit-image=={env_info['packages']['scikit-image']}",
        f"scipy=={env_info['packages']['scipy']}",
        f"torch=={env_info['packages']['torch'].split('+', 1)[0]}",
        f"torchvision=={env_info['packages']['torchvision'].split('+', 1)[0]}",
        "# Optional (only needed when reading camera frames or video via OpenCV):",
        f"# opencv-python=={env_info['packages']['opencv-python']}",
    ]
    (deploy_dir / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")

    # 5. Real Validation sample patches + expected predictions from main repo pipeline
    sample_dir = deploy_dir / "sample_data"
    patches_dir = sample_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)
    samples = _select_validation_samples(root, n_per_class=4, seed=42)

    from PIL import Image

    manifest_rows: list[dict[str, Any]] = []
    sample_arrays: list[np.ndarray] = []
    for sample in samples:
        filename = f"{sample['sample_id']}.png"
        dst_png = patches_dir / filename
        shutil.copy2(sample["source_path"], dst_png)
        with Image.open(dst_png) as im:
            sample_arrays.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
        manifest_rows.append({
            "sample_id": sample["sample_id"],
            "image_path": f"patches/{filename}",
            "ground_truth_label": sample["ground_truth_label"],
            "sequence": sample["sequence"],
            "frame_id": sample["frame_id"],
            "timestamp": sample["timestamp"],
            "patch_bbox": sample["patch_bbox"],
            "camera_pose": sample["camera_pose"],
            "world_x": sample["world_x"],
            "world_y": sample["world_y"],
            "world_z": sample["world_z"],
        })
    pd.DataFrame(manifest_rows).to_csv(sample_dir / "sample_manifest.csv", index=False)

    expected_models: dict[str, list[dict[str, Any]]] = {}
    batch_arr = np.stack(sample_arrays, axis=0)
    for model_name in SUPPORTED_MODEL_NAMES:
        clf = TerrainClassifier(model_name=model_name, device="cpu", package_root=root)
        preds = clf.predict_batch(batch_arr)
        expected_models[model_name] = [
            {
                "sample_id": manifest_rows[i]["sample_id"],
                "ground_truth_label": manifest_rows[i]["ground_truth_label"],
                "class_id": p["class_id"],
                "class_name": p["class_name"],
                "probabilities": p["probabilities"],
                "confidence": p["confidence"],
                "active_models": p["active_models"],
                "early_exit": p["early_exit"],
                "cnn_confidence": p["cnn_confidence"],
            }
            for i, p in enumerate(preds)
        ]
    (sample_dir / "expected_predictions.json").write_text(
        json.dumps(
            {
                "note": (
                    "Reference predictions computed on CPU from locked main repository checkpoints "
                    "using 16 Validation patches (split=='val', seed=42). spatial metadata columns in "
                    "sample_manifest.csv are synthetic placeholders for metadata-preservation testing."
                ),
                "n_samples": len(manifest_rows),
                "models": expected_models,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest_full = write_checksums_and_manifest(deploy_dir, variant="full", env_info=env_info)
    summary: dict[str, Any] = {
        "deploy_dir": str(deploy_dir),
        "full_package_bytes": manifest_full["total_bytes"],
        "full_package_mb": manifest_full["total_mb"],
    }

    if build_zips:
        full_zip = root / "terrain_deployment_full.zip"
        _build_zip_from_dir(deploy_dir, full_zip)
        summary["full_zip"] = str(full_zip)
        summary["full_zip_mb"] = round(full_zip.stat().st_size / (1024 * 1024), 2)
        summary["full_zip_sha256"] = _compute_sha256(full_zip)

    return summary


def finalize_archives(deploy_dir: str | Path, repo_root: str | Path | None = None) -> dict[str, Any]:
    """Refresh SHA256SUMS + manifests and write BOTH Full and Lightweight zip archives.

    Intended to be called AFTER handoff Markdown documents (`AGENTS.md`, `README.md`,
    `INTEGRATION_GUIDE.md`, `MODEL_CARD.md`, `HANDOFF_PROMPT.md`) are written into
    `deploy_dir`, so every archive includes accurate checksums for all files.
    """
    root = resolve_package_root(repo_root)
    d_dir = Path(deploy_dir).resolve()
    env_info = json.loads((d_dir / "environment_info.json").read_text(encoding="utf-8"))

    # Temporary lightweight staging dir with identical files minus best_knn.joblib
    knn_rel = "checkpoints/knn/best_knn.joblib"
    light_stage = root / ".tmp_terrain_deployment_lightweight"
    if light_stage.exists():
        shutil.rmtree(light_stage)
    shutil.copytree(
        d_dir,
        light_stage,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    knn_in_light = light_stage / knn_rel
    if knn_in_light.is_file():
        knn_in_light.unlink()
    manifest_light = write_checksums_and_manifest(light_stage, variant="lightweight", env_info=env_info)
    light_zip = root / "terrain_deployment_lightweight.zip"
    _build_zip_from_dir(light_stage, light_zip)
    shutil.rmtree(light_stage)

    manifest_full = write_checksums_and_manifest(d_dir, variant="full", env_info=env_info)
    full_zip = root / "terrain_deployment_full.zip"
    _build_zip_from_dir(d_dir, full_zip)

    return {
        "deploy_dir": str(d_dir),
        "full_files": manifest_full["total_files"],
        "full_uncompressed_mb": manifest_full["total_mb"],
        "full_zip_path": str(full_zip),
        "full_zip_mb": round(full_zip.stat().st_size / (1024 * 1024), 2),
        "full_zip_sha256": _compute_sha256(full_zip),
        "lightweight_files": manifest_light["total_files"],
        "lightweight_uncompressed_mb": manifest_light["total_mb"],
        "lightweight_zip_path": str(light_zip),
        "lightweight_zip_mb": round(light_zip.stat().st_size / (1024 * 1024), 2),
        "lightweight_zip_sha256": _compute_sha256(light_zip),
    }


__all__ = [
    "build_deployment_package",
    "finalize_archives",
    "write_checksums_and_manifest",
]
