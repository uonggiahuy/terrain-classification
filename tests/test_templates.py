"""Validate YAML and execute notebook scaffold cells without external artifacts."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import nbformat
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("knn", "svm", "random_forest", "cnn")


def load_yaml(name: str) -> dict:
    """Read a project YAML mapping for scaffold contract checks."""
    with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class TemplateTests(unittest.TestCase):
    """Check configuration references, notebook format and portable cell order."""

    def test_yaml_contract(self) -> None:
        """All configs parse; references and artifact destinations agree."""
        names = {p.stem for p in (ROOT / "configs").glob("*.yaml")}
        self.assertEqual(names, {"dataset", "features", *MODELS})
        configs = {name: load_yaml(name) for name in names}
        for config in configs.values():
            self.assertEqual(config["stage"], "scaffold")
        dataset = configs["dataset"]
        self.assertEqual(dataset["num_classes"], 5)
        self.assertEqual(len(set(dataset["candidate_classes"])), 5)
        self.assertIsNone(dataset["class_mapping"])
        self.assertIsInstance(dataset["seed"], int)
        self.assertEqual(dataset["split"]["unit"], "scene_or_sequence")
        self.assertAlmostEqual(sum(dataset["split"]["ratios"].values()), 1.0)
        self.assertIsNone(dataset["split"]["manifest"])
        for path in dataset["paths"].values():
            if path is not None:
                self.assertFalse(Path(path).is_absolute())
                self.assertTrue((ROOT / path).is_dir())
        features = configs["features"]["feature_order"]
        self.assertEqual(len(set(features)), len(features))
        for feature in features:
            self.assertTrue((ROOT / "src/features" / f"{feature}.py").is_file())
        for name in MODELS:
            config = configs[name]
            with self.subTest(model=name):
                self.assertEqual(config["model"], name)
                self.assertEqual(config["selection_metric"], "macro_f1")
                self.assertIsNone(config["run_id"])
                self.assertTrue(config["baseline"])
                self.assertTrue(config["search"])
                for key in ("dataset_config", "feature_config"):
                    if config[key] is not None:
                        self.assertFalse(Path(config[key]).is_absolute())
                        self.assertTrue((ROOT / config[key]).is_file())
                for key in ("checkpoint_dir", "metrics_dir", "figures_dir", "predictions_dir"):
                    self.assertFalse(Path(config[key]).is_absolute())
                    self.assertTrue((ROOT / config[key]).is_dir())
                self.assertEqual(config["checkpoint_filename"], "model.pth" if name == "cnn" else "model.joblib")
                self.assertEqual(config["metadata_filename"], "metadata.json")
                self.assertFalse((ROOT / config["checkpoint_dir"] / config["checkpoint_filename"]).exists())

    def test_notebook_format(self) -> None:
        """Every notebook is valid nbformat with clean, compilable code cells."""
        notebooks = sorted(ROOT.glob("src/**/*.ipynb")) + sorted(ROOT.glob("experiments/*.ipynb"))
        self.assertEqual(len(notebooks), 12)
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
        notebooks = sorted(ROOT.glob("src/**/*.ipynb")) + sorted(ROOT.glob("experiments/*.ipynb"))
        for path in notebooks:
            notebook = nbformat.read(path, as_version=4)
            sources = [c.source for c in notebook.cells if c.cell_type == "code"]
            for cwd in (ROOT, path.parent):
                with self.subTest(notebook=path.name, cwd=str(cwd.relative_to(ROOT))):
                    result = subprocess.run(
                        [sys.executable, "-c", runner], input=json.dumps(sources),
                        cwd=cwd, capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    if path.name.startswith("infer_"):
                        self.assertIn("Chưa có checkpoint/metadata", result.stdout)


if __name__ == "__main__":
    unittest.main()
