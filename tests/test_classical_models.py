"""Synthetic-data tests for SVM, Random Forest, metrics and the feature-table loader."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation.metrics import classification_metrics, measure_latency
from src.models import random_forest, svm
from src.training import experiment, feature_table

CLASSES = ["grass", "mulch", "gravel"]


def toy_data(n: int = 90, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Three well-separated Gaussian blobs in 6 dimensions."""
    rng = np.random.default_rng(seed)
    y = np.repeat(CLASSES, n // 3)
    centers = {name: rng.normal(scale=5, size=6) for name in CLASSES}
    X = np.stack([centers[c] + rng.normal(size=6) for c in y]).astype(np.float32)
    return X, y


class ModelTests(unittest.TestCase):
    """Both classifiers fit and predict separable synthetic data."""

    def test_svm_kernels(self) -> None:
        X, y = toy_data()
        cases = ({"kernel": "linear", "C": 1.0},
                 {"kernel": "rbf", "C": 1.0, "gamma_factor": 1.0, "n_components": 50, "n_features": 6})
        for params in cases:
            with self.subTest(**params):
                model = svm.build_svm_pipeline(**params).fit(X, y)
                self.assertEqual(model.steps[0][0], "scaler")
                self.assertEqual("nystroem" in model.named_steps, params["kernel"] == "rbf")
                self.assertGreater((model.predict(X) == y).mean(), 0.95)
                self.assertEqual(svm.decision_scores(model, X).shape, (len(y), 3))
        calibrated = svm.build_svm_pipeline(kernel="linear", probability=True).fit(X, y)
        np.testing.assert_allclose(svm.decision_scores(calibrated, X).sum(axis=1), 1.0, atol=1e-6)
        with self.assertRaises(ValueError):
            svm.build_svm_pipeline(kernel="poly")

    def test_svm_grid_and_selection(self) -> None:
        search = {"kernel": ["linear", "rbf"], "C": {"linear": [0.1, 1], "rbf": [1, 10]},
                  "gamma_factor": [0.5, 1.0]}
        grid = svm.expand_svm_grid(search)
        self.assertEqual(len(grid), 2 + 4)
        self.assertTrue(all("gamma_factor" not in g for g in grid if g["kernel"] == "linear"))
        rows = [{"kernel": "linear", "C": 0.1, "val_macro_f1": 0.800},
                {"kernel": "rbf", "C": 1, "gamma_factor": 1.0, "val_macro_f1": 0.805}]
        self.assertEqual(svm.select_config(rows)["kernel"], "linear")  # within margin -> simpler
        rows[1]["val_macro_f1"] = 0.83
        self.assertEqual(svm.select_config(rows)["kernel"], "rbf")

    def test_random_forest(self) -> None:
        X, y = toy_data()
        model = random_forest.build_random_forest_pipeline(n_estimators=20, n_jobs=1).fit(X, y)
        self.assertGreater((model.predict(X) == y).mean(), 0.95)
        names = [f"hsv_{i}" for i in range(3)] + [f"hog_{i}" for i in range(3)]
        groups = random_forest.feature_importance_by_group(model, names)
        self.assertAlmostEqual(sum(groups.values()), 1.0, places=5)
        self.assertEqual(len(random_forest.top_features(model, names, k=4)), 4)
        grid = random_forest.expand_random_forest_grid({"n_estimators": [10, 20], "max_depth": [None, 3]})
        self.assertEqual(len(grid), 4)


class MetricTests(unittest.TestCase):
    """Metrics use explicit class order and handle absent classes."""

    def test_metrics(self) -> None:
        y_true = ["grass", "grass", "gravel", "mulch"]
        y_pred = ["grass", "gravel", "gravel", "grass"]
        result = classification_metrics(y_true, y_pred, CLASSES + ["hard_surface"])
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertEqual(result["confusion_matrix"][0], [1, 0, 1, 0])
        self.assertEqual(result["per_class"]["hard_surface"]["support"], 0)
        self.assertLess(result["macro_f1"], result["macro_f1_present_classes"])

    def test_latency(self) -> None:
        stats = measure_latency(lambda batch: batch.sum(axis=1), np.ones((10, 3)), batch_size=4)
        self.assertEqual(stats["batch_size"], 4)
        self.assertGreaterEqual(stats["ms_per_sample_mean"], 0)


class FeatureTableTests(unittest.TestCase):
    """CSV loading, caching, leakage audit, subsampling and run saving."""

    def test_load_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "features.csv"
            csv.write_text(
                "patch_path,split,sequence,frame,x,y,size,label,purity,hsv_h_00,hog_0000\n"
                "a.png,train,s1,0,0,0,64,grass,1.0,0.5,0.1\n"
                "b.png,val,s2,0,0,0,64,mulch,0.9,0.2,0.3\n"
                "c.png,test,s1,0,0,0,64,gravel,0.9,0.1,0.7\n",
                encoding="utf-8",
            )
            cache = Path(tmp) / "cache.npz"
            table = feature_table.load_feature_table(csv, cache)
            self.assertEqual(table.feature_names, ["hsv_h_00", "hog_0000"])
            self.assertEqual(table.X.dtype, np.float32)
            self.assertTrue(cache.is_file())
            cached = feature_table.load_feature_table(csv, cache)
            np.testing.assert_array_equal(cached.X, table.X)
            X_val, y_val = table.subset("val")
            self.assertEqual(y_val.tolist(), ["mulch"])
            self.assertEqual(feature_table.audit_sequence_overlap(table), {"s1": ["test", "train"]})

    def test_subsample_keeps_rare_classes(self) -> None:
        y = np.array(["grass"] * 990 + ["mulch"] * 10)
        X = np.arange(len(y))[:, None]
        X_sub, y_sub = feature_table.stratified_subsample(X, y, 100, seed=1)
        self.assertLessEqual(abs(len(y_sub) - 100), 1)
        self.assertIn("mulch", y_sub)

    def test_grid_search_and_save(self) -> None:
        X, y = toy_data()
        rows = experiment.run_grid_search(
            random_forest.build_random_forest_pipeline,
            [{"n_estimators": 5}, {"n_estimators": 10}], X, y, X, y, CLASSES,
            fixed_params={"n_jobs": 1}, verbose=False,
        )
        self.assertEqual(len(rows), 2)
        best = experiment.best_row(rows)
        model = random_forest.build_random_forest_pipeline(n_estimators=best["n_estimators"], n_jobs=1).fit(X, y)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt, met = Path(tmp) / "ckpt/run", Path(tmp) / "metrics/run"
            experiment.save_sklearn_run(model, {"model": "rf", "x": np.float32(1)}, ckpt, met, {"search": rows})
            self.assertTrue((ckpt / "rf.joblib").is_file())
            self.assertTrue((met / "search.csv").is_file())
            with self.assertRaises(FileExistsError):
                experiment.save_sklearn_run(model, {"model": "rf"}, ckpt, met)


if __name__ == "__main__":
    unittest.main()
