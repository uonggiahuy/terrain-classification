"""Comprehensive unit and real-checkpoint contract tests for Adaptive Ensemble.

Covers:
- Checkpoint loading for KNN, SVM, Random Forest, and MSR-TerrainCNN (EXP06)
- Probability shape (N, 4), canonical class alignment, finiteness, and row sums == 1
- Weighted Soft Voting, Temperature Scaling, SVM margin calibration, RF/KNN calibration
- Fixed and Class-dependent Confidence Gates (including boundary `confidence == threshold`)
- Call-counter proofs that Early Exit NEVER calls feature extraction or KNN/SVM/RF
- Call-counter proofs that Fallback calls feature extraction ONCE and CNN ONCE (never twice)
- Batch modes: all-Early-Exit, all-Fallback, and mixed scatter-back ordering
- AdaptiveEnsemble save/load round-trip and Prediction Cache / sub-split validation
- CPU and CUDA compatibility

Import-safe: heavy real-checkpoint loading is isolated inside tests and skipped only if
checkpoints do not exist on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import yaml

from src.ensemble import (
    CANONICAL_CLASS_NAMES,
    AdaptiveEnsemble,
    HandcraftedFeatureExtractorAdapter,
    ProbabilityCalibrator,
    SVMMarginCalibrator,
    TemperatureScaler,
    align_probability_columns,
    analyze_complementarity,
    apply_class_dependent_threshold,
    apply_fixed_threshold,
    build_validation_splits,
    compute_ece,
    compute_nll,
    load_all_adapters,
    optimize_class_dependent_thresholds,
    optimize_weights,
    run_ens01_to_ens04,
    sweep_fixed_thresholds,
    validate_prediction_cache,
    validate_probabilities,
    weighted_soft_voting,
)
from src.evaluation.benchmark_ensemble import run_ensemble_benchmark
from src.models.ensemble import EnsembleConfig, TerrainEnsemble, align_probabilities_by_class_name

ROOT = Path(__file__).resolve().parents[1]


class _DummyCNNAdapter:
    """Deterministic fake CNN adapter tracking call_count and returning scripted logits."""

    def __init__(self, logits_fn, device: str = "cpu") -> None:
        self.logits_fn = logits_fn
        self.device = torch.device(device)
        self.call_count = 0
        self.sample_count = 0
        self.calibrator = None
        self.checkpoint_path = Path("checkpoints/cnn/dummy/best_model.pth")
        self.metadata_path = Path("checkpoints/cnn/dummy/metadata.json")
        self.architecture_config = {"name": "msr_terrain_cnn"}
        self.normalization = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
        self.checkpoint_load_seconds = 0.01

    def reset_counters(self) -> None:
        self.call_count = 0
        self.sample_count = 0

    def predict_logits(self, images, batch_size: int = 256) -> np.ndarray:
        self.call_count += 1
        self.sample_count += len(images)
        return np.asarray(self.logits_fn(images), dtype=np.float32)

    def predict_proba_from_logits(self, logits: np.ndarray, apply_calibration: bool = True) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        if apply_calibration and self.calibrator is not None:
            return self.calibrator.predict_proba(arr)
        shifted = arr - np.max(arr, axis=1, keepdims=True)
        e = np.exp(shifted)
        return e / np.sum(e, axis=1, keepdims=True)


class _DummyFeatureExtractor:
    """Fake feature extractor tracking invocation counts."""

    def __init__(self) -> None:
        self.call_count = 0
        self.sample_count = 0

    def reset_counters(self) -> None:
        self.call_count = 0
        self.sample_count = 0

    def extract_batch(self, images) -> np.ndarray:
        self.call_count += 1
        self.sample_count += len(images)
        return np.tile(np.linspace(0.0, 1.0, 1822, dtype=np.float32), (len(images), 1))


class _DummySecondaryAdapter:
    """Fake KNN/SVM/RF adapter returning fixed per-class probs and counting calls."""

    def __init__(self, probs_row, key: str = "rf") -> None:
        self.probs_row = np.asarray(probs_row, dtype=np.float64)
        self.key = key
        self.call_count = 0
        self.sample_count = 0
        self.calibrator = None
        self.checkpoint_path = Path(f"checkpoints/{key}/dummy.joblib")
        self.metadata_path = None
        self.normalization = "L2_per_block" if key == "knn" else None
        self.checkpoint_load_seconds = 0.01

    def reset_counters(self) -> None:
        self.call_count = 0
        self.sample_count = 0

    def predict_proba_from_features(self, features: np.ndarray, apply_calibration: bool = True, **kwargs) -> np.ndarray:
        self.call_count += 1
        self.sample_count += len(features)
        return np.tile(self.probs_row, (len(features), 1))


def _make_patch(val: int) -> np.ndarray:
    return np.full((64, 64, 3), int(val), dtype=np.uint8)


class EnsembleUnitTests(unittest.TestCase):
    """Offline mathematical, gating, call-counter, calibration, and cache tests."""

    def test_class_alignment_and_probability_validation(self) -> None:
        source_classes = ("mulch", "hard_surface", "grass", "gravel")
        raw = np.array([[0.1, 0.2, 0.6, 0.1]])  # mulch=0.1, hard_surface=0.2, grass=0.6, gravel=0.1
        aligned = align_probability_columns(raw, source_classes, CANONICAL_CLASS_NAMES)
        np.testing.assert_allclose(aligned[0], [0.6, 0.1, 0.2, 0.1])
        validated = validate_probabilities(aligned, num_classes=4)
        self.assertAlmostEqual(float(validated[0].sum()), 1.0, places=6)

        mapped = align_probabilities_by_class_name(
            {"mulch": 0.1, "hard_surface": 0.2, "grass": 0.6, "gravel": 0.1},
            CANONICAL_CLASS_NAMES,
        )
        np.testing.assert_allclose(mapped, [0.6, 0.1, 0.2, 0.1])

        with self.assertRaises(ValueError):
            validate_probabilities(np.array([[np.nan, 0.5, 0.5, 0.0]]))
        with self.assertRaises(ValueError):
            validate_probabilities(np.array([[-0.1, 0.6, 0.3, 0.2]]))

    def test_weighted_soft_voting_and_optimizer(self) -> None:
        probs = {
            "cnn": np.array([[0.8, 0.1, 0.05, 0.05], [0.1, 0.7, 0.1, 0.1]]),
            "knn": np.array([[0.2, 0.6, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]]),
            "svm": np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.8, 0.05, 0.05]]),
            "rf": np.array([[0.9, 0.05, 0.025, 0.025], [0.05, 0.85, 0.05, 0.05]]),
        }
        w = {"cnn": 0.5, "knn": 0.0, "svm": 0.2, "rf": 0.3}
        # Zero-weight knn may even be omitted when w['knn']==0
        fused = weighted_soft_voting({"cnn": probs["cnn"], "svm": probs["svm"], "rf": probs["rf"]}, w)
        expected0 = 0.5 * probs["cnn"][0] + 0.2 * probs["svm"][0] + 0.3 * probs["rf"][0]
        np.testing.assert_allclose(fused[0], expected0, atol=1e-6)
        np.testing.assert_allclose(fused.sum(axis=1), [1.0, 1.0], atol=1e-6)

        y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        p_good = np.eye(4)[[0, 1, 2, 3, 0, 1, 2, 3]] * 0.85 + 0.0375
        p_noisy = np.full((8, 4), 0.25)
        opt = optimize_weights(
            {"cnn": p_good, "knn": p_noisy, "svm": p_noisy, "rf": p_good},
            y,
            step=0.25,
            refine_step=None,
        )
        self.assertGreater(opt["best_macro_f1"]["macro_f1"], 0.99)

    def test_calibration_reduces_overconfidence_nll_and_svm_margin_calibrator(self) -> None:
        rng = np.random.default_rng(42)
        y = np.repeat(np.arange(4), 60)
        logits = np.zeros((240, 4), dtype=np.float64)
        logits[np.arange(240), y] = 4.0
        logits += rng.normal(0.0, 2.2, size=(240, 4))

        ts = TemperatureScaler().fit(logits, y)
        self.assertGreater(ts.temperature, 0.0)
        p_before = np.exp(logits - logits.max(axis=1, keepdims=True))
        p_before /= p_before.sum(axis=1, keepdims=True)
        p_after = ts.predict_proba(logits)
        self.assertLessEqual(compute_nll(p_after, y), compute_nll(p_before, y) + 1e-6)
        self.assertEqual(ts.predict_proba(logits).shape, (240, 4))
        ece, bins_info = compute_ece(p_after, y, n_bins=10)
        self.assertGreaterEqual(ece, 0.0)
        self.assertEqual(len(bins_info["bins"]), 10)

        # Round-trip save/load for TemperatureScaler & SVMMarginCalibrator & ProbabilityCalibrator
        with tempfile.TemporaryDirectory() as tmp:
            ts_path = Path(tmp) / "ts.json"
            ts.save(ts_path)
            ts_loaded = TemperatureScaler.load(ts_path)
            np.testing.assert_allclose(ts.predict_proba(logits[:5]), ts_loaded.predict_proba(logits[:5]))

            svm_cal = SVMMarginCalibrator(method="multinomial_logistic").fit(logits, y)
            svm_path = Path(tmp) / "svm_cal.joblib"
            svm_cal.save(svm_path)
            svm_loaded = SVMMarginCalibrator.load(svm_path)
            p_svm = svm_loaded.predict_proba(logits[:5])
            self.assertEqual(p_svm.shape, (5, 4))
            np.testing.assert_allclose(p_svm.sum(axis=1), np.ones(5), atol=1e-6)

            prob_cal = ProbabilityCalibrator(method="ovr_sigmoid").fit(p_before, y)
            prob_path = Path(tmp) / "rf_cal.joblib"
            prob_cal.save(prob_path)
            p_rf = ProbabilityCalibrator.load(prob_path).predict_proba(p_before[:5])
            self.assertEqual(p_rf.shape, (5, 4))
            np.testing.assert_allclose(p_rf.sum(axis=1), np.ones(5), atol=1e-6)

    def test_fixed_and_class_dependent_gate_boundary_and_call_counters(self) -> None:
        # Patch pixel value encodes scripted logits:
        # val == 10 -> exact prob [0.90, 0.05, 0.025, 0.025] (conf == 0.90, pred=grass)
        # val == 20 -> prob [0.10, 0.55, 0.25, 0.10] (conf == 0.55, pred=gravel)
        # val == 30 -> prob [0.02, 0.03, 0.92, 0.03] (conf == 0.92, pred=hard_surface)
        def scripted_logits(patches):
            rows = []
            p10 = np.log([0.90, 0.05, 0.025, 0.025])
            p20 = np.log([0.10, 0.55, 0.25, 0.10])
            p30 = np.log([0.02, 0.03, 0.92, 0.03])
            for p in patches:
                v = int(p[0, 0, 0])
                if v == 10:
                    rows.append(p10)
                elif v == 20:
                    rows.append(p20)
                else:
                    rows.append(p30)
            return np.asarray(rows, dtype=np.float32)

        cnn = _DummyCNNAdapter(scripted_logits)
        ext = _DummyFeatureExtractor()
        knn = _DummySecondaryAdapter([0.05, 0.15, 0.70, 0.10], key="knn")
        svm = _DummySecondaryAdapter([0.05, 0.15, 0.70, 0.10], key="svm")
        rf = _DummySecondaryAdapter([0.05, 0.15, 0.70, 0.10], key="rf")
        weights = {"cnn": 0.4, "knn": 0.1, "svm": 0.2, "rf": 0.3}

        ens_fixed = AdaptiveEnsemble(
            cnn_adapter=cnn,
            secondary_adapters={"knn": knn, "svm": svm, "rf": rf},
            feature_extractor=ext,
            weights=weights,
            gating_mode="fixed",
            global_threshold=0.90,
            use_calibration=False,
        )

        # 1. Exact boundary confidence == 0.90 MUST Early Exit (0 feature extraction, 0 secondary calls)
        ens_fixed.reset_counters()
        res_boundary = ens_fixed.predict(_make_patch(10))
        self.assertTrue(res_boundary["early_exit"])
        self.assertEqual(res_boundary["active_models"], ["cnn"])
        self.assertAlmostEqual(res_boundary["cnn_confidence"], 0.90, places=6)
        self.assertEqual(ens_fixed.get_call_counts(), {"cnn": 1, "feature_extractor": 0, "knn": 0, "svm": 0, "rf": 0})

        # 2. Fallback sample (conf 0.55 < 0.90) calls CNN ONCE, feature extractor ONCE, ML ONCE each
        ens_fixed.reset_counters()
        res_fb = ens_fixed.predict(_make_patch(20))
        self.assertFalse(res_fb["early_exit"])
        self.assertEqual(res_fb["active_models"], ["cnn", "knn", "svm", "rf"])
        self.assertEqual(ens_fixed.get_call_counts(), {"cnn": 1, "feature_extractor": 1, "knn": 1, "svm": 1, "rf": 1})
        self.assertEqual(ext.sample_count, 1)

        # 3. All-Early-Exit batch -> ZERO feature extractor / secondary calls
        ens_fixed.reset_counters()
        res_all_ee = ens_fixed.predict_batch([_make_patch(10), _make_patch(30)])
        self.assertTrue(all(r["early_exit"] for r in res_all_ee))
        self.assertEqual(ens_fixed.get_call_counts(), {"cnn": 1, "feature_extractor": 0, "knn": 0, "svm": 0, "rf": 0})

        # 4. All-Fallback batch -> CNN ONCE, feature_extractor ONCE on all 2 samples
        ens_fixed.reset_counters()
        res_all_fb = ens_fixed.predict_batch([_make_patch(20), _make_patch(20)])
        self.assertTrue(all(not r["early_exit"] for r in res_all_fb))
        self.assertEqual(ens_fixed.get_call_counts(), {"cnn": 1, "feature_extractor": 1, "knn": 1, "svm": 1, "rf": 1})
        self.assertEqual(ext.sample_count, 2)

        # 5. Mixed batch [EE(10), FB(20), EE(30)] -> exact scatter back + only 1 sample extracted
        ens_fixed.reset_counters()
        res_mixed = ens_fixed.predict_batch([_make_patch(10), _make_patch(20), _make_patch(30)])
        self.assertEqual([r["early_exit"] for r in res_mixed], [True, False, True])
        self.assertEqual(res_mixed[0]["class_name"], "grass")
        self.assertEqual(res_mixed[1]["class_name"], "hard_surface")  # shifted by fallback ML models
        self.assertEqual(res_mixed[2]["class_name"], "hard_surface")
        self.assertEqual(ext.sample_count, 1)
        self.assertEqual(rf.sample_count, 1)

        # 6. Class-dependent gate: hard_surface threshold 0.95 forces val=30 (conf=0.92) into Fallback,
        # while grass threshold 0.90 lets val=10 (conf=0.90) Early Exit.
        ens_cls = AdaptiveEnsemble(
            cnn_adapter=cnn,
            secondary_adapters={"knn": knn, "svm": svm, "rf": rf},
            feature_extractor=ext,
            weights=weights,
            gating_mode="class_dependent",
            class_thresholds={"grass": 0.90, "gravel": 0.90, "hard_surface": 0.95, "mulch": 0.85},
            use_calibration=False,
        )
        ens_cls.reset_counters()
        res_cls = ens_cls.predict_batch([_make_patch(10), _make_patch(30)])
        self.assertEqual([r["early_exit"] for r in res_cls], [True, False])
        self.assertEqual(ext.sample_count, 1)

        # 7. Skip zero-weight model in Fallback
        ens_pruned = AdaptiveEnsemble(
            cnn_adapter=cnn,
            secondary_adapters={"knn": knn, "svm": svm, "rf": rf},
            feature_extractor=ext,
            weights={"cnn": 0.5, "knn": 0.0, "svm": 0.2, "rf": 0.3},
            gating_mode="fixed",
            global_threshold=0.90,
            use_calibration=False,
            skip_zero_weight_models=True,
        )
        ens_pruned.reset_counters()
        res_pruned = ens_pruned.predict(_make_patch(20))
        self.assertEqual(res_pruned["active_models"], ["cnn", "svm", "rf"])
        self.assertEqual(ens_pruned.get_call_counts()["knn"], 0)

    def test_prediction_cache_validation_and_frame_block_splits(self) -> None:
        n = 36
        seq = np.array(["park-8"] * 12 + ["trail-4"] * 12 + ["village"] * 12)
        frames = np.array([f"frame_{i % 6}" for i in range(n)])
        paths = np.array([f"val/class/p_{i}.png" for i in range(n)])
        y_true = np.array([i % 4 for i in range(n)], dtype=np.int64)
        logits = np.zeros((n, 4), dtype=np.float32)
        logits[np.arange(n), y_true] = 3.0
        probs = np.full((n, 4), 0.1, dtype=np.float32)
        probs[np.arange(n), y_true] = 0.7

        cache = {
            "patch_path": paths,
            "sequence": seq,
            "frame": frames,
            "split": np.array(["val"] * n),
            "y_true": y_true,
            "cnn_logits": logits,
            "cnn_probs": probs,
            "knn_probs": probs,
            "svm_margins": logits,
            "svm_probs_uncalibrated": probs,
            "rf_probs": probs,
        }
        summary = validate_prediction_cache(cache)
        self.assertEqual(summary["n_samples"], n)

        splits = build_validation_splits(cache, ratios=(0.30, 0.40, 0.30))
        cal_f = set(splits["subsets"]["calibration"]["frame_ids"])
        tune_f = set(splits["subsets"]["tuning"]["frame_ids"])
        eval_f = set(splits["subsets"]["eval"]["frame_ids"])
        self.assertTrue(cal_f.isdisjoint(tune_f))
        self.assertTrue(cal_f.isdisjoint(eval_f))
        self.assertTrue(tune_f.isdisjoint(eval_f))
        self.assertEqual(len(splits["loso_folds"]), 3)

        bad_cache = dict(cache)
        bad_cache["patch_path"] = np.array(["dup.png"] * n)
        with self.assertRaises(ValueError):
            validate_prediction_cache(bad_cache)

    def test_ens01_to_ens04_and_complementarity_and_threshold_sweep(self) -> None:
        y = np.array([0, 1, 1, 2, 2, 3, 0, 1])
        # Sample 1 & 2 are gravel confused by CNN as hard_surface (col 2), repaired by RF
        cnn_p = np.array([
            [0.92, 0.03, 0.03, 0.02],
            [0.05, 0.30, 0.55, 0.10],  # gravel -> hs (conf 0.55)
            [0.02, 0.35, 0.60, 0.03],  # gravel -> hs (conf 0.60)
            [0.01, 0.02, 0.94, 0.03],
            [0.02, 0.45, 0.50, 0.03],
            [0.02, 0.03, 0.03, 0.92],
            [0.95, 0.02, 0.01, 0.02],
            [0.02, 0.91, 0.04, 0.03],
        ])
        rf_p = np.array([
            [0.80, 0.10, 0.05, 0.05],
            [0.05, 0.85, 0.05, 0.05],  # fixes sample 1
            [0.05, 0.80, 0.10, 0.05],  # fixes sample 2
            [0.05, 0.05, 0.85, 0.05],
            [0.05, 0.10, 0.80, 0.05],
            [0.05, 0.05, 0.05, 0.85],
            [0.85, 0.05, 0.05, 0.05],
            [0.05, 0.85, 0.05, 0.05],
        ])
        comp = analyze_complementarity(y, cnn_p, rf_p, rf_p, rf_p)
        self.assertEqual(comp["gravel_to_hard_surface_analysis"]["cnn_gravel_to_hard_surface_count"], 2)
        self.assertEqual(comp["gravel_to_hard_surface_analysis"]["repaired_by_rf"], 2)

        w = {"cnn": 0.4, "knn": 0.1, "svm": 0.1, "rf": 0.4}
        probs_map = {"cnn": cnn_p, "knn": rf_p, "svm": rf_p, "rf": rf_p}
        ens_res = run_ens01_to_ens04(
            y_true=y,
            calibrated_probs=probs_map,
            uncalibrated_probs=probs_map,
            weights=w,
            fixed_threshold=0.80,
            class_thresholds={"grass": 0.85, "gravel": 0.90, "hard_surface": 0.95, "mulch": 0.85},
        )
        self.assertIn("ENS01_full_weighted_soft_voting", ens_res)
        self.assertIn("ENS02_adaptive_fixed", ens_res)
        self.assertIn("ENS03_adaptive_class_dependent", ens_res)
        self.assertIn("ENS04_adaptive_no_calibration", ens_res)
        self.assertEqual(ens_res["ENS02_adaptive_fixed"]["adaptive"]["net_error_reduction"], 2)
        self.assertIn("patch_level_iou", ens_res["ENS02_adaptive_fixed"]["hard_surface_metrics"])
        for bkey in ("base_knn", "base_svm", "base_rf", "base_cnn"):
            self.assertEqual(ens_res[bkey]["adaptive"]["average_active_models"], 1.0)

        sweep = sweep_fixed_thresholds(cnn_p, weighted_soft_voting(probs_map, w), y)
        self.assertEqual(len(sweep["sweep"]), 50)
        cls_opt = optimize_class_dependent_thresholds(cnn_p, weighted_soft_voting(probs_map, w), y)
        self.assertGreater(cls_opt["n_candidates_evaluated"], 0)

    def test_terrain_ensemble_compat_and_cuda_if_available(self) -> None:
        cfg = EnsembleConfig(weights={"cnn": 1.0})
        te = TerrainEnsemble(cfg)
        te.validate_alignment()
        if torch.cuda.is_available():
            from src.ensemble.model_adapters import resolve_device

            self.assertEqual(resolve_device("auto").type, "cuda")


class RealCheckpointEnsembleTests(unittest.TestCase):
    """Verify real 4-model checkpoint loading, round-trip save/load, and Early Exit."""

    @classmethod
    def setUpClass(cls) -> None:
        with (ROOT / "configs/ensemble.yaml").open(encoding="utf-8") as f:
            cls.ens_cfg = yaml.safe_load(f)
        paths = [ROOT / v["checkpoint_path"] for v in cls.ens_cfg["components"].values()]
        cls.checkpoints_present = all(p.is_file() for p in paths)
        cls.adapters = None
        if cls.checkpoints_present:
            cls.adapters = load_all_adapters(
                components_config=cls.ens_cfg["components"],
                project_root=ROOT,
                device="auto",
                target_classes=CANONICAL_CLASS_NAMES,
            )

    def test_load_real_checkpoints_and_inference(self) -> None:
        if not self.checkpoints_present or self.adapters is None:
            self.skipTest("Base checkpoints not all present on disk.")

        patches = [_make_patch(40), _make_patch(120)]
        for key in ("cnn", "knn", "svm", "rf"):
            ad = self.adapters[key]
            if key == "svm":
                probs = ad.predict_proba(patches, apply_calibration=False, allow_uncalibrated_softmax=True)
            else:
                probs = ad.predict_proba(patches)
            self.assertEqual(probs.shape, (2, 4), f"{key} shape mismatch")
            self.assertTrue(np.isfinite(probs).all(), f"{key} produced NaN/Inf")
            np.testing.assert_allclose(probs.sum(axis=1), np.ones(2), atol=1e-4)

        # Verify AdaptiveEnsemble save -> load round-trip on real checkpoints + relative paths
        with tempfile.TemporaryDirectory() as tmp:
            cal = TemperatureScaler(temperature=1.25)
            svm_cal = SVMMarginCalibrator(method="temperature_scaling").fit(
                np.array([[2.0, -1.0, -1.0, -1.0], [-1.0, 2.0, -1.0, -1.0], [-1.0, -1.0, 2.0, -1.0], [-1.0, -1.0, -1.0, 2.0]]),
                np.array([0, 1, 2, 3]),
            )
            self.adapters["cnn"].set_calibrator(cal)
            self.adapters["svm"].set_calibrator(svm_cal)
            ens = AdaptiveEnsemble(
                cnn_adapter=self.adapters["cnn"],
                secondary_adapters={"knn": self.adapters["knn"], "svm": self.adapters["svm"], "rf": self.adapters["rf"]},
                feature_extractor=self.adapters["feature_extractor"],
                weights={"cnn": 0.55, "knn": 0.05, "svm": 0.15, "rf": 0.25},
                gating_mode="fixed",
                global_threshold=0.90,
                use_calibration=True,
            )
            run_dir = Path(tmp) / "smoke_save"
            cfg_path = ens.save(run_dir, project_root=ROOT, exist_ok=False)
            with self.assertRaises(FileExistsError):
                ens.save(run_dir, project_root=ROOT, exist_ok=False)

            refs = json.loads((run_dir / "model_references.json").read_text())
            self.assertFalse(Path(refs["cnn"]["checkpoint_path"]).is_absolute())

            loaded = AdaptiveEnsemble.load(cfg_path, project_root=ROOT, device="auto")
            out_orig = ens.predict_batch(patches)
            out_load = loaded.predict_batch(patches)
            for a, b in zip(out_orig, out_load):
                self.assertEqual(a["class_id"], b["class_id"])
                np.testing.assert_allclose(a["probabilities"], b["probabilities"], atol=1e-5)

            # Verify load_inactive=False skips loading w_knn==0 while preserving model_references.json on re-save
            ens_no_knn = AdaptiveEnsemble(
                cnn_adapter=self.adapters["cnn"],
                secondary_adapters={"knn": self.adapters["knn"], "svm": self.adapters["svm"], "rf": self.adapters["rf"]},
                feature_extractor=self.adapters["feature_extractor"],
                weights={"cnn": 0.41, "knn": 0.0, "svm": 0.48, "rf": 0.11},
                gating_mode="class_dependent",
                class_thresholds={"grass": 0.50, "gravel": 0.80, "hard_surface": 0.80, "mulch": 0.50},
                use_calibration=True,
                skip_zero_weight_models=True,
            )
            nk_dir = Path(tmp) / "no_knn_save"
            nk_cfg = ens_no_knn.save(nk_dir, project_root=ROOT, exist_ok=False)
            nk_loaded = AdaptiveEnsemble.load(nk_cfg, project_root=ROOT, device="auto", load_inactive=False)
            self.assertNotIn("knn", nk_loaded.secondary_adapters)
            nk_resave = Path(tmp) / "no_knn_resave"
            nk_loaded.save(nk_resave, project_root=ROOT, exist_ok=False)
            resaved_refs = json.loads((nk_resave / "model_references.json").read_text())
            self.assertEqual(resaved_refs["knn"]["checkpoint_path"], "checkpoints/knn/best_knn.joblib")

            # Mini latency benchmark check (real patches, no cache)
            bench = run_ensemble_benchmark(loaded, patches, batch_sizes=(1, 2), warmup=1, max_repeats=2)
            self.assertFalse(bench["uses_prediction_cache"])
            self.assertIn("adaptive_ensemble", bench["models"])


if __name__ == "__main__":
    unittest.main()
