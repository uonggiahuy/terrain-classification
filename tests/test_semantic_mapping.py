"""Offline tests for patch-to-ground projection and semantic map scoring."""

import math
import unittest

import numpy as np

from src.simulation.semantic_mapping import (UNKNOWN, CameraModel, GridSpec, accumulate_votes, label_at,
                                             map_from_votes, map_metrics, patch_anchors, patch_footprint,
                                             to_occupancy)

CAMERA = CameraModel(320, 240, 1.25, 0.244)


class SemanticMappingTests(unittest.TestCase):
    def test_projection_geometry(self) -> None:
        v = 120 + CAMERA.focal_px * 0.244  # one metre ahead
        x, y = CAMERA.pixels_to_ground(np.array([160.0]), np.array([v]), 2.0, 3.0, math.pi / 2)
        np.testing.assert_allclose([x[0], y[0]], [2.0, 4.0], atol=1e-9)
        # A pixel right of centre lies to the robot's right: -y when facing +x.
        _, y = CAMERA.pixels_to_ground(np.array([200.0]), np.array([v]), 0, 0, 0)
        self.assertLess(y[0], 0)
        with self.assertRaises(ValueError):
            CAMERA.pixels_to_ground(np.array([1.0]), np.array([120.0]), 0, 0, 0)

    def test_votes_unknown_and_occupancy(self) -> None:
        grid = GridSpec(0, 0, 0.25, 8, 8)
        votes = np.zeros((8, 8, 4), int)
        accumulate_votes(votes, grid, np.array([0.1, 0.1, 99.0]), np.array([0.1, 0.1, 0.1]), 2)
        accumulate_votes(votes, grid, np.array([0.1]), np.array([0.1]), 0)
        labels = map_from_votes(votes)
        self.assertEqual(labels[0, 0], 2)
        self.assertEqual((labels == UNKNOWN).sum(), 63)
        occupancy = to_occupancy(np.array([2, 0, UNKNOWN]), 2)
        self.assertEqual(occupancy.tolist(), [0, 100, -1])

    def test_regions_and_anchors(self) -> None:
        regions = [{"rect": [0, 0, 2, 2], "index": 1}, {"rect": [1, 0, 2, 2], "index": 2}]
        out = label_at(np.array([0.5, 1.5, 5.0]), np.array([1.0, 1.0, 1.0]), regions, 0)
        self.assertEqual(out.tolist(), [1, 2, 0])
        self.assertEqual(len(patch_anchors(320, [176, 160], 32)), 18)
        x, _ = patch_footprint(CAMERA, (128, 176), 0, 0, 0)
        self.assertTrue(0.44 < x.min() and x.max() < 0.98)

    def test_map_metrics_counts_fp_fn(self) -> None:
        truth = np.array([[2, 2, 0, 0]])
        pred = np.array([[2, 0, 2, UNKNOWN]])
        m = map_metrics(truth, pred, ["grass", "gravel", "hard_surface", "mulch"], 2)
        self.assertEqual((m["fp_cells"], m["fn_cells"]), (1, 1))
        self.assertAlmostEqual(m["coverage"], 0.75)
        self.assertAlmostEqual(m["map_accuracy"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
