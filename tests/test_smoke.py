"""Offline scaffold checks; no dataset or third-party packages required."""

import importlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ScaffoldSmokeTests(unittest.TestCase):
    """Check package imports and the agreed repository structure."""

    def test_imports(self) -> None:
        """Package and model placeholders import without optional ML libraries."""
        for name in (
            "src", "src.preprocessing", "src.features", "src.models",
            "src.evaluation", "src.demo", "src.models.knn", "src.models.svm",
            "src.models.random_forest", "src.models.cnn",
        ):
            with self.subTest(module=name):
                self.assertIsNotNone(importlib.import_module(name).__doc__)

    def test_layout(self) -> None:
        """Required folders exist with placeholders where empty."""
        for name in (
            "data/raw", "data/processed", "data/splits", "experiments",
            "results", "reports",
        ):
            with self.subTest(directory=name):
                self.assertTrue((ROOT / name / ".gitkeep").is_file())
        for name in ("configs", "tests"):
            self.assertTrue((ROOT / name).is_dir())

    def test_metadata(self) -> None:
        """Five-class target is explicit and unverified mapping stays unset."""
        config = json.loads((ROOT / "configs/project.json").read_text())
        self.assertEqual(config["num_classes"], 5)
        self.assertIsNone(config["class_mapping"])
        self.assertEqual(config["split_unit"], "scene_or_sequence")
        self.assertIsInstance(config["seed"], int)
        for path in config["paths"].values():
            self.assertFalse(Path(path).is_absolute())
            self.assertTrue((ROOT / path).is_dir())

    def test_skills(self) -> None:
        """All six project skills and operating rules remain available."""
        self.assertTrue((ROOT / "AGENTS.md").is_file())
        for name in (
            "project-bootstrap", "rugd-data-pipeline", "terrain-feature-engineering",
            "traditional-ml-experiments", "cnn-training", "model-evaluation",
        ):
            self.assertTrue((ROOT / ".agents/skills" / name / "SKILL.md").is_file())


if __name__ == "__main__":
    unittest.main()
