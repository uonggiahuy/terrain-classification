"""Offline architecture checks; no dataset, weights or ML frameworks required."""

import importlib
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("knn", "svm", "random_forest", "cnn", "ensemble")


class ScaffoldSmokeTests(unittest.TestCase):
    """Verify portable packages, required folders and artifact ignore rules."""

    def test_imports(self) -> None:
        """Every src module imports without loading data or running experiments."""
        for path in sorted((ROOT / "src").rglob("*.py")):
            parts = path.relative_to(ROOT).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            name = ".".join(parts)
            with self.subTest(module=name):
                self.assertIsNotNone(importlib.import_module(name).__doc__)

    def test_layout(self) -> None:
        """The agreed modules and empty artifact folders are present."""
        files = [
            "src/preprocessing/dataset.py", "src/preprocessing/split_dataset.py",
            "src/preprocessing/patch_extraction.py", "src/features/color_histogram.py",
            "src/features/lbp.py", "src/features/hog.py", "src/features/feature_extractor.py",
            "src/inference/model_loader.py", "src/inference/predictor.py",
            "src/inference/patch_predictor.py", "src/inference/realtime_predictor.py",
            "src/models/cnn_utils.py",
            "src/evaluation/metrics.py", "src/evaluation/visualization.py",
            "src/simulation/README.md", "src/simulation/camera_interface.py",
            "src/simulation/terrain_classifier.py", "src/simulation/robot_demo.py",
            "src/backend/README.md", "frontend/README.md",
            "reports/architecture.md", "reports/dataset_compatibility_audit.md",
            "reports/dataset_reaudit_v2.md", "reports/project_refactor_report.md",
            "reports/cnn_implementation_report.md", "reports/cnn_code_review_fixes.md",
        ]
        for name in MODELS:
            files.extend([
                f"src/models/{name}.py", f"src/training/train_{name}.ipynb",
                f"src/inference/infer_{name}.ipynb",
                f"checkpoints/{name}/.gitkeep", f"results/metrics/{name}/.gitkeep",
            ])
        files.extend(f"{name}/.gitkeep" for name in (
            "data/raw", "data/processed", "data/splits", "reports",
            "checkpoints/cnn/rugd_hard_surface_data",
            "results/figures", "results/figures/cnn",
            "results/figures/cnn/rugd_hard_surface_data",
            "results/metrics/cnn/rugd_hard_surface_data",
            "results/predictions", "results/predictions/cnn",
            "results/predictions/cnn/rugd_hard_surface_data",
            "results/metrics/simulation",
        ))
        for name in files:
            with self.subTest(path=name):
                self.assertTrue((ROOT / name).is_file())
        for folder in ("src/backend", "frontend"):
            self.assertEqual([p.name for p in (ROOT / folder).iterdir()], ["README.md"])

    def test_skill_routes(self) -> None:
        """AGENTS routes to all ten existing skills with valid frontmatter."""
        import yaml

        routes = re.findall(r"`(\.agents/skills/[^`]+/SKILL\.md)`", (ROOT / "AGENTS.md").read_text())
        self.assertEqual(len(set(routes)), 10)
        for route in routes:
            path = ROOT / route
            with self.subTest(skill=path.parent.name):
                self.assertTrue(path.is_file(), f"Missing skill file: {route}")
                text = path.read_text()
                self.assertTrue(text.startswith("---\n"))
                metadata = yaml.safe_load(text.split("---", 2)[1])
                self.assertEqual(metadata["name"], path.parent.name)
                self.assertTrue(metadata["description"])

    def test_gitignore(self) -> None:
        """Weights/data/videos/USD/secrets stay excluded while small handoff files survive."""
        blocked = (
            "data/raw/rgb/frame.png", "data/raw/annotations/frame.txt",
            "data/processed/cache/features.npy", "data/processed/patches.csv",
            "data/splits/bulk.npy", "checkpoints/knn/run/model.joblib",
            "checkpoints/ensemble/run/model.joblib",
            "data/datasets/features.csv", "data/features/train/metadata.csv",
            "data/rugd_hard_surface_data/manifest.csv",
            "data/rugd_hard_surface_data/features.npz",
            "data/features-smoke/train/metadata.csv",
            "checkpoints/cnn/run/model.pth", "checkpoints/cnn/run/arbitrary.csv",
            "src/models/model.ckpt", ".env", "secrets.json", ".venv/lib/test.py",
            "src/training/.ipynb_checkpoints/train_knn-checkpoint.ipynb",
            "frontend/node_modules/example/index.js", "frontend/dist/index.js",
            ".DS_Store", "results/predictions/run/bulk.npy", "results/large.bin",
            "demo.mp4", "scene.usdc",
        )
        retained = (
            "data/raw/.gitkeep", "data/processed/.gitkeep", "data/splits/.gitkeep",
            "data/splits/v1/scenes.json", "data/splits/scenes.csv",
            "configs/dataset.yaml", "configs/ensemble.yaml",
            "checkpoints/knn/.gitkeep", "checkpoints/ensemble/.gitkeep",
            "checkpoints/knn/run/metadata.json", "checkpoints/ensemble/run/metadata.json",
            "results/metrics/knn/.gitkeep", "results/metrics/ensemble/.gitkeep",
            "results/metrics/simulation/.gitkeep",
            "results/metrics/knn/run/metrics.json", "results/metrics/svm/run/metrics.csv",
            "results/metrics/simulation/run/metrics.json",
            "results/figures/.gitkeep", "results/figures/run/confusion_matrix.png",
            "results/predictions/.gitkeep", "results/predictions/run/summary.json",
            "src/training/train_cnn.ipynb", "src/training/train_ensemble.ipynb",
            "src/inference/predictor.py", "src/inference/patch_predictor.py",
            "reports/architecture.md",
        )
        for expected, paths in ((0, blocked), (1, retained)):
            for name in paths:
                with self.subTest(path=name):
                    result = subprocess.run(
                        ["git", "check-ignore", "--no-index", "-q", name],
                        cwd=ROOT, capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, expected, result.stderr)


if __name__ == "__main__":
    unittest.main()
