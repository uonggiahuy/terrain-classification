"""Unit and integration tests for Unified Inference API (`TerrainClassifier`) and batch runner.

Works directly from the main repository + `checkpoints/` with ZERO dependency
on `terrain_deployment/` or the external RUGD training dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

from src.inference import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    SUPPORTED_MODEL_NAMES,
    TerrainClassifier,
    run_batch_inference,
    validate_rgb_batch_arrays,
    validate_rgb_patch_array,
)
from src.inference.model_loader import normalize_model_name, resolve_package_root
from src.inference.smoke_test import (
    generate_synthetic_smoke_patches,
    verify_checkpoint_checksums,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PREDS_FILE = ROOT / "tests/fixtures/unified_inference_smoke_expected.json"
ALL_CHECKPOINTS_PRESENT = all(
    (ROOT / rel).is_file()
    for rel in (
        "checkpoints/knn/best_knn.joblib",
        "checkpoints/svm/svm_20261211-122001/svm.joblib",
        "checkpoints/random_forest/random_forest_20261211-132821/random_forest.joblib",
        "checkpoints/cnn/rugd_hard_surface_data/EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/best_model.pth",
        "checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/ensemble_config.json",
    )
)


class UnifiedInferenceOfflineContractTests(unittest.TestCase):
    """Offline checks requiring no trained checkpoints or dataset bytes."""

    def test_canonical_constants_and_model_aliases(self) -> None:
        self.assertEqual(
            CANONICAL_CLASS_NAMES, ("grass", "gravel", "hard_surface", "mulch")
        )
        self.assertEqual(
            CANONICAL_CLASS_TO_INDEX,
            {"grass": 0, "gravel": 1, "hard_surface": 2, "mulch": 3},
        )
        self.assertEqual(
            SUPPORTED_MODEL_NAMES,
            ("knn", "svm", "random_forest", "cnn", "adaptive_ensemble"),
        )
        self.assertEqual(normalize_model_name("rf"), "random_forest")
        self.assertEqual(normalize_model_name(" Adaptive_Ensemble "), "adaptive_ensemble")
        with self.assertRaises(ValueError):
            normalize_model_name("unknown_model")

    def test_rgb_validation_guards(self) -> None:
        good = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertEqual(validate_rgb_patch_array(good).shape, (64, 64, 3))
        self.assertEqual(len(validate_rgb_batch_arrays(np.zeros((0, 64, 64, 3), dtype=np.uint8))), 0)

        for bad in (
            np.zeros((32, 32, 3), dtype=np.uint8),
            np.zeros((64, 64), dtype=np.uint8),
            np.zeros((64, 64, 4), dtype=np.uint8),
            np.zeros((64, 64, 3), dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                validate_rgb_patch_array(bad)

        with self.assertRaises(TypeError):
            validate_rgb_patch_array([[0, 0, 0]])

    def test_missing_knn_error_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_root = Path(tmpdir)
            (fake_root / "configs").mkdir()
            (fake_root / "configs/features.yaml").write_text(
                (ROOT / "configs/features.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError) as ctx:
                TerrainClassifier(model_name="knn", device="cpu", package_root=fake_root)
            self.assertIn("best_knn.joblib", str(ctx.exception))

    def test_resolve_package_root_works_regardless_of_cwd(self) -> None:
        self.assertEqual(resolve_package_root(), ROOT)


@unittest.skipUnless(
    ALL_CHECKPOINTS_PRESENT and EXPECTED_PREDS_FILE.is_file(),
    "Requires official checkpoints extracted at checkpoints/ and synthetic expected fixture",
)
class UnifiedInferenceIntegrationTests(unittest.TestCase):
    """End-to-end integration tests across all 5 real checkpoints using synthetic patches."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.batch_arr, cls.metadata_list = generate_synthetic_smoke_patches()
        cls.expected_doc = json.loads(EXPECTED_PREDS_FILE.read_text(encoding="utf-8"))

    def test_all_20_locked_checkpoint_checksums_match(self) -> None:
        verified = verify_checkpoint_checksums(ROOT, skip_knn=False)
        self.assertEqual(len(verified), 20)

    def test_all_five_models_uniform_contract_and_expected_parity(self) -> None:
        expected_keys = {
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
            with self.subTest(model_name=model_name):
                clf = TerrainClassifier(model_name=model_name, device="cpu", package_root=ROOT)
                single_out = clf.predict(self.batch_arr[0], metadata=self.metadata_list[0])
                batch_out = clf.predict_batch(self.batch_arr, metadata_list=self.metadata_list)
                self.assertEqual(set(single_out.keys()), expected_keys)
                self.assertEqual(single_out["metadata"], self.metadata_list[0])
                single_out["metadata"]["world_x"] = -999.0
                self.assertNotEqual(self.metadata_list[0]["world_x"], -999.0)

                exp_rows = self.expected_doc["models"][model_name]
                self.assertEqual(len(batch_out), len(exp_rows))
                for pred, exp in zip(batch_out, exp_rows):
                    self.assertEqual(pred["class_id"], exp["class_id"])
                    self.assertEqual(pred["class_name"], exp["class_name"])
                    self.assertEqual(pred["early_exit"], exp["early_exit"])
                    self.assertEqual(pred["active_models"], exp["active_models"])
                    probs = np.asarray(pred["probabilities"], dtype=np.float64)
                    self.assertTrue(np.isfinite(probs).all())
                    self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
                    self.assertTrue(
                        np.allclose(probs, np.asarray(exp["probabilities"], dtype=np.float64), atol=1e-5)
                    )
                    if model_name == "svm":
                        self.assertAlmostEqual(
                            float(pred["confidence"]), float(probs[pred["class_id"]]), places=6
                        )

    def test_adaptive_ensemble_skips_knn_and_early_exit_extracts_zero_features(self) -> None:
        clf = TerrainClassifier(model_name="adaptive_ensemble", device="cpu", package_root=ROOT)
        self.assertNotIn("knn", clf._ensemble.secondary_adapters)
        exp_ens = self.expected_doc["models"]["adaptive_ensemble"]
        ee_idx = [i for i, r in enumerate(exp_ens) if r["early_exit"] is True]
        fb_idx = [i for i, r in enumerate(exp_ens) if r["early_exit"] is False]
        self.assertGreater(len(ee_idx), 0)
        self.assertGreater(len(fb_idx), 0)

        clf.reset_counters()
        ee_res = clf.predict_batch([self.batch_arr[i] for i in ee_idx])
        counts_ee = clf.get_call_counts()
        self.assertTrue(all(r["early_exit"] is True and r["active_models"] == ["cnn"] for r in ee_res))
        self.assertEqual(counts_ee["feature_extractor_samples"], 0)
        self.assertEqual(counts_ee["knn"], 0)
        self.assertEqual(counts_ee["svm"], 0)
        self.assertEqual(counts_ee["random_forest"], 0)

        clf.reset_counters()
        fb_res = clf.predict_batch([self.batch_arr[i] for i in fb_idx])
        counts_fb = clf.get_call_counts()
        self.assertTrue(
            all(
                r["early_exit"] is False and r["active_models"] == ["cnn", "svm", "random_forest"]
                for r in fb_res
            )
        )
        self.assertEqual(counts_fb["feature_extractor_samples"], len(fb_idx))
        self.assertEqual(counts_fb["knn"], 0)

    def test_batch_runner_manifest_and_folder_preserve_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            patch_dir = tmp / "patches"
            patch_dir.mkdir()
            man_rows: list[dict] = []
            for idx, meta in enumerate(self.metadata_list):
                img_name = f"patch_{idx:02d}.png"
                Image.fromarray(self.batch_arr[idx], mode="RGB").save(patch_dir / img_name)
                man_rows.append({"image_path": f"patches/{img_name}", **meta})
            man_csv = tmp / "manifest.csv"
            pd.DataFrame(man_rows).to_csv(man_csv, index=False)

            out_manifest_csv = tmp / "manifest_out.csv"
            out_folder_csv = tmp / "folder_out.csv"
            summary_json = tmp / "summary.json"

            summary_m = run_batch_inference(
                model_name="adaptive_ensemble",
                manifest_csv=man_csv,
                output_csv=out_manifest_csv,
                device="cpu",
                batch_size=4,
                package_root=ROOT,
                summary_json=summary_json,
            )
            self.assertEqual(summary_m["total_samples"], len(self.batch_arr))
            self.assertTrue(summary_json.is_file())
            df_out = pd.read_csv(out_manifest_csv, dtype=str, keep_default_na=False)
            for col in ("frame_id", "timestamp", "patch_bbox", "camera_pose", "world_x", "world_y", "world_z"):
                self.assertIn(col, df_out.columns)
                self.assertEqual(list(df_out[col]), [str(r[col]) for r in man_rows])

            summary_d = run_batch_inference(
                model_name="cnn",
                input_dir=patch_dir,
                output_csv=out_folder_csv,
                device="cpu",
                batch_size=4,
                package_root=ROOT,
            )
            self.assertEqual(summary_d["total_samples"], len(self.batch_arr))
            self.assertTrue(out_folder_csv.is_file())


if __name__ == "__main__":
    unittest.main()
