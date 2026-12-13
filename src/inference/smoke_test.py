"""Repository-native smoke test for Unified Inference API (`TerrainClassifier`) and checkpoints.

Validates:
1. Runtime dependencies (`numpy`, `pandas`, `Pillow`, `PyYAML`, `joblib`, `scikit-learn`,
   `scikit-image`, `scipy`, `torch`, `torchvision`).
2. SHA-256 checksums of all 20 official checkpoint, metadata, and calibration files
   extracted from `checkpoints_handoff.zip` (zero dependency on `terrain_deployment/`
   or training dataset `data/rugd_hard_surface_data/`).
3. Canonical class mapping and strict `(64, 64, 3)` `uint8` RGB validation guards.
4. All 5 methods (`knn`, `svm`, `random_forest`, `cnn`, `adaptive_ensemble`) on
   deterministic synthetic RGB patches covering both Early Exit (`N=6`) and Fallback (`N=2`).
5. Verification that `adaptive_ensemble` skips feature extraction during Early Exit and
   never loads or invokes `knn`.
6. Batch CLI (`python -m src.inference.batch_runner`) manifest metadata preservation.

Run from repository root:
    python -m src.inference.smoke_test

Import-safe: zero checkpoint loading or CLI execution on import.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Sequence

import numpy as np

from .model_loader import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    SUPPORTED_MODEL_NAMES,
    resolve_package_root,
)
from .predictor import TerrainClassifier

LOCKED_CHECKPOINT_SHA256: dict[str, str] = {
    "checkpoints/knn/best_knn.joblib": (
        "3fd39257da290f805d965af6b4fa3272976d4884bef6b578624b9649f2a9d555"
    ),
    "checkpoints/svm/svm_20261211-122001/svm.joblib": (
        "763e8b8c883be634ea1bcc44884f12a7cbcca901da48d8df24be1137d4defd57"
    ),
    "checkpoints/svm/svm_20261211-122001/metadata.json": (
        "c0973bf3147740539acde8ee0dc3bb118350a50b5226f5952caaca381a0507df"
    ),
    "checkpoints/random_forest/random_forest_20261211-132821/random_forest.joblib": (
        "61f1e87886d8cee9ba7e51ff063a679e44e7b0b611e8a48ccc625cb9a49ea32c"
    ),
    "checkpoints/random_forest/random_forest_20261211-132821/metadata.json": (
        "60d8feeb4c41e19912b67a73b380477284bcdabf83e207382be7d1cfa5524f8b"
    ),
    "checkpoints/cnn/rugd_hard_surface_data/EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/best_model.pth": (
        "8fe204e2f953ee3e2ff7a0c54e5628962b91121e3ad9c4b9a4870a0255a27a66"
    ),
    "checkpoints/cnn/rugd_hard_surface_data/EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/metadata.json": (
        "7289d24548ffcb416afbba549d277b5a11ee2fc9b1bd0e0db2d3f1df484019ab"
    ),
    "checkpoints/cnn/rugd_hard_surface_data/EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/class_mapping.json": (
        "c2bdd70ebdb7662a0138056436db47fed1f25e467ab9eac1386e21f7b912b5fd"
    ),
    "checkpoints/cnn/rugd_hard_surface_data/EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/normalization.json": (
        "f2ffb8da4a6f8c2db200bbfd929b90d11f5b299a3c8670695868a0b52bbf08b0"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/ensemble_config.json": (
        "88c81fb7bb49835f048fe14fb1715452e1c42f7e578712bd018223e5257b0af7"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/fusion_weights.json": (
        "2d886470d3f49b66cf28c2284d39130187afe8a0b7f5cfa1bb9a17c39ebe802d"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/confidence_thresholds.json": (
        "ffd0a0e0ef648f6010b3f30534c21a0079ee925e17992bea4894b9748dd324cf"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/model_references.json": (
        "fe0c496497947ae60d5bdabf489b4859ea03ef873fd1d160ffcf1c5ef990235c"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/metadata.json": (
        "67bc723565f7061c9f5d4ea1c2aed69c797ac0cc7c764336502a2dbd85a3b215"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/lock_manifest_checksums.json": (
        "f03cd1d64765c53cd45dc62837754d21ccce488b2ad460a900e22839195cde0d"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/cnn_temperature.json": (
        "7a0b44914966b705d4453903c0abf045a9e45cea04f3e02e2ccd1bf066465759"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/svm_calibrator.joblib": (
        "51c90105e6d4ec95cd26c5ee30451bbb23ddaef7d35f858b1b7ea161bfbec22a"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/rf_calibrator.joblib": (
        "f0cd60117b00daf04951a114a39f2dc79d8f9df6f2e5d8d95acc10cb9f600878"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/knn_calibrator.joblib": (
        "76b37b8884dd677dffbb1da2ab7c658b65db28430f30375174f4443e3f637620"
    ),
    "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/calibration/calibration_summary.json": (
        "222029be8f54c963f066817f2dd270c58ba2d5b601752178a6cf31d23cf00feb"
    ),
}


def compute_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def generate_synthetic_smoke_patches(seed: int = 2026) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate 8 deterministic (64, 64, 3) uint8 RGB procedural patches + robotics metadata.

    Requires zero external datasets or image files while exercising both Early Exit
    and Fallback paths in the locked Adaptive Ensemble.
    """
    rng = np.random.default_rng(seed)
    p0 = np.clip(
        np.array([60, 130, 45], dtype=np.int32) + rng.integers(-25, 26, (64, 64, 3)),
        0,
        255,
    ).astype(np.uint8)
    p1 = np.clip(
        np.array([85, 85, 88], dtype=np.int32) + rng.integers(-4, 5, (64, 64, 3)),
        0,
        255,
    ).astype(np.uint8)
    coarse = np.repeat(np.repeat(rng.integers(70, 175, (16, 16, 1)), 4, axis=0), 4, axis=1)
    p2 = np.clip(coarse + rng.integers(-15, 16, (64, 64, 3)), 0, 255).astype(np.uint8)
    streaks = np.repeat(rng.integers(55, 120, (64, 16, 1)), 4, axis=1)
    p3 = np.clip(np.concatenate([streaks + 25, streaks, streaks - 20], axis=2), 0, 255).astype(
        np.uint8
    )
    p4 = np.vstack([p0[:32], p1[32:]])
    p5 = np.hstack([p1[:, :32], p3[:, 32:]])
    p6 = np.clip(
        np.linspace(60, 160, 64, dtype=np.float32)[None, :, None]
        + rng.integers(-35, 36, (64, 64, 3)),
        0,
        255,
    ).astype(np.uint8)
    p7 = (
        ((np.indices((64, 64)).sum(axis=0) // 4) % 2)[:, :, None].astype(np.uint8)
        * np.array([40, 45, 42], dtype=np.uint8)
        + np.array([75, 72, 70], dtype=np.uint8)
    ).astype(np.uint8)

    batch = np.stack([p0, p1, p2, p3, p4, p5, p6, p7], axis=0)
    metadata = [
        {
            "sample_id": f"smoke_{idx:02d}",
            "frame_id": f"front_cam_{idx:03d}",
            "timestamp": f"{1700000000.0 + idx * 0.1:.3f}",
            "patch_bbox": f"[{32 + (idx % 4) * 64},{128 + (idx // 4) * 64},64,64]",
            "camera_pose": "[0.0,0.0,0.45,0.0,0.18,0.0]",
            "world_x": round(1.0 + idx * 0.5, 3),
            "world_y": round(-0.5 + (idx % 3) * 0.4, 3),
            "world_z": 0.0,
        }
        for idx in range(len(batch))
    ]
    return batch, metadata


def verify_checkpoint_checksums(
    repo_root: Path,
    skip_knn: bool = False,
) -> list[str]:
    """Verify SHA-256 digests for all extracted handoff checkpoint & calibration artifacts."""
    verified: list[str] = []
    for rel, expected_sha in LOCKED_CHECKPOINT_SHA256.items():
        if skip_knn and rel == "checkpoints/knn/best_knn.joblib":
            continue
        target = repo_root / rel
        if not target.is_file():
            raise FileNotFoundError(
                f"Missing required checkpoint/calibration artifact: {rel}. "
                "Download checkpoints_handoff.zip and extract it at the repository root."
            )
        actual_sha = compute_sha256(target)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )
        verified.append(rel)
    return verified


def run_smoke_suite(
    repo_root: str | Path | None = None,
    skip_knn: bool = False,
    skip_checksums: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end repository smoke tests and return structured report."""
    import pandas as pd
    from PIL import Image
    import torch

    root = resolve_package_root(repo_root)
    print(f"[INFO] Repository root: {root}")
    print(f"[INFO] Current working directory: {Path.cwd()}")

    # 1. Dependency checks
    dep_versions: dict[str, str] = {}
    for pkg in (
        "numpy",
        "pandas",
        "PIL",
        "yaml",
        "joblib",
        "sklearn",
        "skimage",
        "scipy",
        "torch",
        "torchvision",
    ):
        mod = importlib.import_module(pkg)
        ver = str(getattr(mod, "__version__", "unknown"))
        dep_versions[pkg] = ver
        print(f"  [DEP] {pkg}: {ver}")

    # 2. Locked artifact checksum check
    checked_files: list[str] = []
    if not skip_checksums:
        checked_files = verify_checkpoint_checksums(root, skip_knn=skip_knn)
        print(f"[PASS] Locked checkpoint & calibration SHA-256 verified ({len(checked_files)} files)")

    # 3. Canonical mapping
    assert CANONICAL_CLASS_NAMES == ("grass", "gravel", "hard_surface", "mulch")
    assert CANONICAL_CLASS_TO_INDEX == {"grass": 0, "gravel": 1, "hard_surface": 2, "mulch": 3}

    # 4. Synthetic patches + expected fixture
    batch_arr, metadata_list = generate_synthetic_smoke_patches()
    fixture_path = root / "tests/fixtures/unified_inference_smoke_expected.json"
    expected_doc = json.loads(fixture_path.read_text(encoding="utf-8"))

    # 5. RGB validation guard checks
    ens_clf = TerrainClassifier(model_name="adaptive_ensemble", device="cpu", package_root=root)
    for bad in (
        np.zeros((32, 32, 3), dtype=np.uint8),
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((64, 64, 4), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
    ):
        try:
            ens_clf.predict(bad)
            raise AssertionError(f"Expected ValueError for shape={bad.shape}, dtype={bad.dtype}")
        except ValueError:
            pass
    try:
        ens_clf.predict(batch_arr[0].tolist())  # type: ignore[arg-type]
        raise AssertionError("Expected TypeError for non-ndarray input")
    except TypeError:
        pass
    print("[PASS] Strict RGB (64, 64, 3) uint8 input validation passed")

    # 6. Early Exit vs Fallback & KNN non-loading check
    assert "knn" not in ens_clf._ensemble.secondary_adapters
    exp_ens = expected_doc["models"]["adaptive_ensemble"]
    ee_idx = [i for i, r in enumerate(exp_ens) if r["early_exit"] is True]
    fb_idx = [i for i, r in enumerate(exp_ens) if r["early_exit"] is False]
    assert len(ee_idx) > 0 and len(fb_idx) > 0

    ens_clf.reset_counters()
    ee_res = ens_clf.predict_batch([batch_arr[i] for i in ee_idx])
    ee_counts = ens_clf.get_call_counts()
    assert all(r["early_exit"] is True and r["active_models"] == ["cnn"] for r in ee_res)
    assert ee_counts["feature_extractor_samples"] == 0 and ee_counts["knn"] == 0
    assert ee_counts["svm"] == 0 and ee_counts["random_forest"] == 0

    ens_clf.reset_counters()
    fb_res = ens_clf.predict_batch([batch_arr[i] for i in fb_idx])
    fb_counts = ens_clf.get_call_counts()
    assert all(
        r["early_exit"] is False and r["active_models"] == ["cnn", "svm", "random_forest"]
        for r in fb_res
    )
    assert fb_counts["feature_extractor_samples"] == len(fb_idx) and fb_counts["knn"] == 0
    print(
        f"[PASS] Adaptive Ensemble Early Exit (N={len(ee_idx)}, extractor=0) & "
        f"Fallback (N={len(fb_idx)}, KNN=not loaded) verified"
    )

    # 7. All 5 models single + batch + expected parity
    required_keys = {
        "class_id",
        "class_name",
        "probabilities",
        "confidence",
        "active_models",
        "latency_ms",
        "early_exit",
        "cnn_confidence",
        "metadata",
    }
    for model_name in SUPPORTED_MODEL_NAMES:
        if skip_knn and model_name == "knn":
            print("[SKIP] knn skipped (--skip-knn)")
            continue
        clf = TerrainClassifier(model_name=model_name, device="cpu", package_root=root)
        single0 = clf.predict(batch_arr[0], metadata=metadata_list[0])
        batch_out = clf.predict_batch(batch_arr, metadata_list=metadata_list)
        assert set(single0.keys()) == required_keys
        assert single0["metadata"] == metadata_list[0]
        exp_rows = expected_doc["models"][model_name]
        max_diff = 0.0
        for idx, (pred, exp) in enumerate(zip(batch_out, exp_rows)):
            assert set(pred.keys()) == required_keys
            assert pred["class_id"] == exp["class_id"]
            assert pred["class_name"] == exp["class_name"]
            assert pred["early_exit"] == exp["early_exit"]
            assert pred["active_models"] == exp["active_models"]
            assert pred["metadata"] == metadata_list[idx]
            probs = np.asarray(pred["probabilities"], dtype=np.float64)
            assert np.isfinite(probs).all() and abs(float(probs.sum()) - 1.0) < 1e-5
            diff = float(np.max(np.abs(probs - np.asarray(exp["probabilities"], dtype=np.float64))))
            max_diff = max(max_diff, diff)
            assert diff < 1e-5, f"{model_name}[{idx}] probability diff={diff}"
        print(f"[PASS] {model_name} (cpu): {len(batch_out)}/{len(batch_out)} match (max_prob_diff={max_diff:.2e})")

    # 8. CUDA parity if GPU available
    if torch.cuda.is_available():
        for gpu_model in ("cnn", "adaptive_ensemble"):
            gclf = TerrainClassifier(model_name=gpu_model, device="cuda", package_root=root)
            g_out = gclf.predict_batch(batch_arr)
            exp_rows = expected_doc["models"][gpu_model]
            max_diff = max(
                float(np.max(np.abs(np.asarray(p["probabilities"]) - np.asarray(e["probabilities"]))))
                for p, e in zip(g_out, exp_rows)
            )
            assert all(p["class_id"] == e["class_id"] for p, e in zip(g_out, exp_rows))
            assert max_diff < 2e-3, f"{gpu_model} CUDA vs CPU max_diff={max_diff:.2e} exceeded 2e-3"
            print(f"[PASS] {gpu_model} (cuda): 8/8 class match (max_prob_diff={max_diff:.2e})")
    else:
        print("[INFO] CUDA unavailable on host; GPU check skipped.")

    # 9. Batch runner CLI with temporary synthetic PNGs & metadata manifest
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        patch_dir = tmp / "patches"
        patch_dir.mkdir()
        man_rows: list[dict[str, Any]] = []
        for idx, meta in enumerate(metadata_list):
            img_name = f"patch_{idx:02d}.png"
            Image.fromarray(batch_arr[idx], mode="RGB").save(patch_dir / img_name)
            man_rows.append({"image_path": f"patches/{img_name}", **meta})
        man_csv = tmp / "manifest.csv"
        out_csv = tmp / "preds.csv"
        pd.DataFrame(man_rows).to_csv(man_csv, index=False)

        cmd = [
            sys.executable,
            "-m",
            "src.inference.batch_runner",
            "--manifest",
            str(man_csv),
            "--output",
            str(out_csv),
            "--model",
            "adaptive_ensemble",
            "--device",
            "cpu",
            "--package-root",
            str(root),
        ]
        res = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
        df_out = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
        assert len(df_out) == len(batch_arr)
        for col in ("frame_id", "timestamp", "patch_bbox", "camera_pose", "world_x", "world_y", "world_z"):
            assert col in df_out.columns
            assert list(df_out[col]) == [str(r[col]) for r in man_rows]
        print("[PASS] python -m src.inference.batch_runner metadata preservation verified")

    print("[PASS] ALL REPOSITORY UNIFIED INFERENCE SMOKE TESTS PASSED.")
    return {
        "repo_root": str(root),
        "checksums_verified": len(checked_files),
        "dependencies": dep_versions,
        "status": "PASS",
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for repository-native Unified Inference API smoke test."""
    parser = argparse.ArgumentParser(
        description="Verify main-repo Unified Inference API, locked checkpoints, and 5 models."
    )
    parser.add_argument(
        "--skip-knn",
        action="store_true",
        help="Skip KNN checkpoint check and inference (when best_knn.joblib is omitted).",
    )
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Skip SHA-256 verification of files in checkpoints/.",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Optional repository root override.",
    )
    args = parser.parse_args(argv)
    run_smoke_suite(
        repo_root=args.repo_root,
        skip_knn=args.skip_knn,
        skip_checksums=args.skip_checksums,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LOCKED_CHECKPOINT_SHA256",
    "compute_sha256",
    "generate_synthetic_smoke_patches",
    "main",
    "run_smoke_suite",
    "verify_checkpoint_checksums",
]
