"""Validate YAML and execute notebook scaffold cells without external artifacts."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import nbformat
import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASSICAL_MODELS = ("knn", "svm", "random_forest")
ALL_MODELS = (*CLASSICAL_MODELS, "cnn", "ensemble")
EXTERNAL_PREP_NOTEBOOKS = {"RUGD_Tuan1_Colab.ipynb", "RUGD_Chuan_bi_KNN.ipynb"}


def load_yaml(name: str) -> dict:
    """Read a project YAML mapping for scaffold contract checks."""
    with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class TemplateTests(unittest.TestCase):
    """Check configuration references, notebook format and portable cell order."""

    def test_yaml_contract(self) -> None:
        """All nine configs parse; references and artifact destinations agree."""
        expected_configs = {
            "dataset", "features", *ALL_MODELS, "inference", "simulation"
        }
        names = {p.stem for p in (ROOT / "configs").glob("*.yaml")}
        self.assertEqual(names, expected_configs)
        configs = {name: load_yaml(name) for name in names}

        self.assertEqual(configs["dataset"]["stage"], "active")
        self.assertEqual(configs["features"]["stage"], "implemented")
        self.assertEqual(configs["cnn"]["stage"], "ready_for_training")
        self.assertEqual(configs["ensemble"]["stage"], "ready_for_training")
        for name in (*CLASSICAL_MODELS, "inference", "simulation"):
            self.assertEqual(configs[name]["stage"], "scaffold")

        dataset = configs["dataset"]
        self.assertEqual(dataset["num_classes"], 4)
        self.assertEqual(len(set(dataset["candidate_classes"])), 4)
        self.assertEqual(set(dataset["class_mapping"]), set(dataset["candidate_classes"]))
        self.assertEqual(sorted(dataset["class_mapping"].values()), list(range(4)))
        self.assertIsInstance(dataset["seed"], int)
        self.assertEqual(dataset["split"]["unit"], "scene_or_sequence")
        self.assertEqual(dataset["split"]["compatibility_status"], "synchronized_v2_verified_no_leakage")
        self.assertAlmostEqual(sum(dataset["split"]["ratios"].values()), 1.0)
        for path in dataset["paths"].values():
            if path is not None:
                self.assertFalse(Path(path).is_absolute())
                self.assertNotIn("results (1)", str(path))
        self.assertTrue(
            str(dataset["paths"]["traditional_ml_features_npz"]).endswith("features.npz")
        )
        for variant in dataset["cnn_variants"].values():
            for key in ("manifest", "sampling_config"):
                if key in variant:
                    self.assertNotIn("results (1)", str(variant[key]))
        for tracked_dir in ("raw", "processed", "splits"):
            self.assertTrue((ROOT / dataset["paths"][tracked_dir]).is_dir())

        features = configs["features"]["feature_order"]
        self.assertEqual(configs["features"]["output_dimension"], 1822)
        self.assertEqual(configs["features"]["hog"]["provenance"], "verified_against_rugd_features_py")
        self.assertEqual(len(set(features)), len(features))
        for feature in features:
            self.assertTrue((ROOT / "src/features" / f"{feature}.py").is_file())

        for name in CLASSICAL_MODELS:
            config = configs[name]
            with self.subTest(model=name):
                self.assertEqual(config["model"], name)
                self.assertEqual(config["selection_metric"], "macro_f1")
                self.assertIsNone(config["run_id"])
                self.assertTrue(config["baseline"])
                self.assertTrue(config["search"])
                for key in ("dataset_config", "feature_config"):
                    self.assertFalse(Path(config[key]).is_absolute())
                    self.assertTrue((ROOT / config[key]).is_file())
                for key in ("checkpoint_dir", "metrics_dir", "figures_dir", "predictions_dir"):
                    self.assertFalse(Path(config[key]).is_absolute())
                    self.assertTrue((ROOT / config[key]).is_dir())
                self.assertEqual(config["checkpoint_filename"], f"{name}.joblib")
                self.assertEqual(config["metadata_filename"], "metadata.json")
                self.assertFalse((ROOT / config["checkpoint_dir"] / config["checkpoint_filename"]).exists())

        cnn = configs["cnn"]
        self.assertEqual(cnn["model"]["name"], "custom_cnn")
        self.assertEqual(cnn["model"]["input_channels"], 3)
        self.assertEqual(cnn["model"]["image_size"], 64)
        self.assertEqual(cnn["model"]["num_classes"], dataset["num_classes"])
        self.assertEqual(cnn["training"]["selection_metric"], "macro_f1")
        self.assertIn(cnn["dataset"]["variant"], {"full", "reduced"})
        self.assertEqual(cnn["checkpoint_filename"], "best_model.pth")
        self.assertEqual(set(cnn["experiment_presets"]), {"EXP01", "EXP02", "EXP03", "EXP04", "EXP05", "EXP06"})
        for key in ("checkpoint_dir", "metrics_dir", "figures_dir", "predictions_dir"):
            self.assertFalse(Path(cnn[key]).is_absolute())
            self.assertTrue((ROOT / cnn[key]).is_dir())
        self.assertFalse((ROOT / cnn["checkpoint_dir"] / cnn["checkpoint_filename"]).exists())

        ens = configs["ensemble"]
        self.assertEqual(ens["model"], "ensemble")
        self.assertEqual(ens["evaluation"]["selection_metric"], "macro_f1")
        self.assertEqual(set(ens["components"]), {"knn", "svm", "random_forest", "cnn"})
        self.assertIsNone(ens["ensemble"]["selected_method"])
        for key in ("checkpoint_dir", "metrics_dir", "figures_dir", "predictions_dir"):
            self.assertFalse(Path(ens[key]).is_absolute())
            self.assertTrue((ROOT / ens[key]).is_dir())

        inf = configs["inference"]
        self.assertEqual(inf["input"]["patch_size"], 64)
        self.assertEqual(inf["input"]["color_space"], "RGB")
        self.assertTrue((ROOT / inf["dataset_config"]).is_file())
        self.assertTrue((ROOT / inf["feature_config"]).is_file())

        sim = configs["simulation"]
        self.assertIsNone(sim["environment"]["isaac_sim_version"])
        self.assertTrue((ROOT / sim["metrics_dir"]).is_dir())

    def test_notebook_format(self) -> None:
        """Template notebooks are clean; external Colab prep notebooks are format-validated."""
        for name in sorted(EXTERNAL_PREP_NOTEBOOKS):
            source = ROOT / "src/preprocessing" / name
            if source.is_file():
                with self.subTest(prep_notebook=name):
                    nbformat.validate(nbformat.read(source, as_version=4))

        notebooks = [
            p for p in sorted(ROOT.glob("src/**/*.ipynb")) + sorted(ROOT.glob("experiments/*.ipynb"))
            if p.name not in EXTERNAL_PREP_NOTEBOOKS
        ]
        self.assertEqual(len(notebooks), 14)
        for path in notebooks:
            with self.subTest(notebook=str(path.relative_to(ROOT))):
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                self.assertTrue(any(c.cell_type == "markdown" for c in notebook.cells))
                for index, cell in enumerate(notebook.cells):
                    if cell.cell_type == "code":
                        self.assertEqual(cell.outputs, [])
                        self.assertIsNone(cell.execution_count)
                        compile(cell.source, f"{path.name}:cell-{index}", "exec")

    def test_notebook_sequential_execution(self) -> None:
        """Run each template in a fresh Python namespace from root and its folder."""
        runner = (
            "import json, sys; namespace = {'__name__': '__main__'}; "
            "cells = json.load(sys.stdin); "
            "[exec(compile(code, '<notebook-cell>', 'exec'), namespace) for code in cells]"
        )
        notebooks = [
            p for p in sorted(ROOT.glob("src/**/*.ipynb")) + sorted(ROOT.glob("experiments/*.ipynb"))
            if p.name not in EXTERNAL_PREP_NOTEBOOKS
        ]
        for path in notebooks:
            notebook = nbformat.read(path, as_version=4)
            sources = [c.source for c in notebook.cells if c.cell_type == "code"]
            env = {**os.environ, "MPLBACKEND": "Agg", "TERRAIN_SCAFFOLD_ONLY": "1"}
            for cwd in (ROOT, path.parent):
                with self.subTest(notebook=path.name, cwd=str(cwd.relative_to(ROOT))):
                    result = subprocess.run(
                        [sys.executable, "-c", runner], input=json.dumps(sources),
                        cwd=cwd, env=env, capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    if path.name.startswith("infer_"):
                        self.assertIn("Chưa có checkpoint/metadata", result.stdout)


if __name__ == "__main__":
    unittest.main()
