"""Offline design checks for the semantic-navigation scenarios (no simulator needed)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

from src.simulation.semantic_mapping import GridSpec, label_at

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "sim_tb4_semantic_nav"))
import scenario  # noqa: E402
import terrain  # noqa: E402

CLASSES = sorted(yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())["class_mapping"])


class ScenarioTests(unittest.TestCase):
    def test_designs(self) -> None:
        for name in scenario.NAMES:
            with self.subTest(scenario=name):
                cfg, _ = scenario.load(name)
                world, nav, size = cfg["world"], cfg["navigation"], cfg["world"]["size"]
                self.assertEqual(sorted({world["base"], *(r["label"] for r in world["regions"])}), CLASSES)
                grid = GridSpec(0, 0, 0.25, round(size / 0.25), round(size / 0.25))
                x, y = grid.centers()
                covered = np.zeros(x.shape, int)
                for region in world["regions"]:
                    x0, y0, x1, y1 = region["rect"]
                    self.assertTrue(0 <= x0 < x1 <= size and 0 <= y0 < y1 <= size, region)
                    covered += (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
                self.assertLessEqual(covered.max(), 1, "regions overlap")
                regions = [{"rect": r["rect"], "index": CLASSES.index(r["label"])} for r in world["regions"]]
                free = label_at(x, y, regions, CLASSES.index(world["base"])) == CLASSES.index(
                    cfg["map"]["free_class"])
                # A 0.25 m margin on each side (> robot radius) must still leave a connected route.
                parts, _ = ndimage.label(ndimage.binary_erosion(free, np.ones((3, 3))))
                row, col, _ = grid.cells([nav["start"]["x"], nav["goal"]["x"]], [nav["start"]["y"], nav["goal"]["y"]])
                a, b = parts[row, col]
                self.assertTrue(a > 0 and a == b, "B is not reachable from A over allowed terrain")

    def test_allowed_terrain_is_drivable(self) -> None:
        """Bumps under the robot must stay below the TurtleBot 4 caster clearance (2-4 mm)."""
        for name in scenario.NAMES:
            with self.subTest(scenario=name):
                cfg, _ = scenario.load(name)
                step = cfg["relief"]["step"]
                cells, _ = terrain.label_cells(cfg["world"], CLASSES, step)
                height = terrain.height_field(cells, CLASSES, cfg["relief"], cfg["seed"])
                reach = np.arange(-3, 4)  # +-0.15 m, about the robot radius
                gy, gx = np.meshgrid(reach, reach, indexing="ij")
                design = np.column_stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
                free = ndimage.binary_erosion(cells == CLASSES.index(cfg["map"]["free_class"]), np.ones((9, 9)))
                bumps = []
                for row, col in np.argwhere(free)[::37]:
                    z = height[row + gy, col + gx].ravel()
                    residual = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
                    bumps.append(np.ptp(residual))
                self.assertLess(np.percentile(bumps, 95), 0.004)


if __name__ == "__main__":
    unittest.main()
