"""Offline tests for the realtime semantic map (synthetic images and poses only)."""

import math
import unittest

import numpy as np

from src.simulation.online_mapping import OnlineSemanticMap, PoseBuffer, find_route, known_part
from src.simulation.semantic_mapping import UNKNOWN, CameraModel, GridSpec


class PoseBufferTests(unittest.TestCase):
    def test_interpolates_and_wraps_yaw(self) -> None:
        poses = PoseBuffer()
        self.assertIsNone(poses.at(0.0))
        poses.add(1.0, 0.0, 0.0, math.pi - 0.1)
        poses.add(2.0, 1.0, 2.0, -math.pi + 0.1)
        x, y, yaw = poses.at(1.5)
        np.testing.assert_allclose((x, y), (0.5, 1.0))
        self.assertAlmostEqual(math.cos(yaw), -1.0)
        self.assertIsNone(poses.at(3.0))


class OnlineSemanticMapTests(unittest.TestCase):
    def setUp(self) -> None:
        camera = CameraModel(width=320, height=240, hfov_rad=1.25, height_m=0.2435)
        self.online = OnlineSemanticMap(camera, GridSpec(0.0, 0.0, 0.25, 40, 40), 4, [176, 160], 32)

    def test_patches_follow_anchor_order(self) -> None:
        image = np.zeros((240, 320, 3), np.uint8)
        u, v = self.online.anchors[5]
        image[v, u] = 9
        patches = self.online.patches(image)
        self.assertEqual(patches.shape, (18, 64, 64, 3))
        self.assertEqual(patches[5, 0, 0].tolist(), [9, 9, 9])

    def test_map_starts_unknown_and_fills_only_ahead(self) -> None:
        self.assertTrue((self.online.labels() == UNKNOWN).all())
        self.assertEqual(self.online.add_frame(np.full(18, 2), (5.0, 5.0, 0.0)), 18)
        labels = self.online.labels()
        self.assertEqual(set(np.unique(labels)), {UNKNOWN, 2})
        rows, cols = np.nonzero(labels == 2)
        self.assertTrue(cols.min() * 0.25 >= 5.0 and cols.max() * 0.25 < 6.5)
        self.assertTrue((labels[:, :20] == UNKNOWN).all())

    def test_unchanged_pose_does_not_vote_again(self) -> None:
        self.online.add_frame(np.full(18, 1), (5.0, 5.0, 0.0))
        before = self.online.votes.copy()
        self.assertEqual(self.online.add_frame(np.full(18, 3), (5.005, 5.0, 0.01)), 0)
        np.testing.assert_array_equal(self.online.votes, before)
        self.assertEqual(self.online.add_frame(np.full(18, 3), (5.05, 5.0, 0.0)), 18)

    def test_patches_beyond_the_map_are_dropped(self) -> None:
        self.assertEqual(self.online.add_frame(np.full(18, 1), (9.8, 5.0, 0.0)), 0)
        self.assertEqual(self.online.votes.sum(), 0)

    def test_occupancy_follows_the_free_class(self) -> None:
        self.online.votes[:, :10, 2] = 100.0
        self.online.votes[:, 10:20, 0] = 100.0
        self.assertEqual(self.online.occupancy(2)[5, [9, 10, 25]].tolist(), [0, 100, -1])
        self.online.mark_visited(4.0, 1.25, 2.6)
        self.assertEqual(self.online.occupancy(2)[5, [9, 15, 25]].tolist(), [0, 100, 0])


class RouteTests(unittest.TestCase):
    def test_goes_around_forbidden_cells(self) -> None:
        grid = np.zeros((9, 9), int)
        grid[:7, 4] = 100
        route = find_route(grid, (1, 1), (1, 7))
        self.assertEqual((route[0], route[-1]), ((1, 1), (1, 7)))
        self.assertTrue(all(grid[cell] == 0 for cell in route))
        grid[:, 4] = 100
        self.assertIsNone(find_route(grid, (1, 1), (1, 7)))

    def test_keeps_to_the_middle(self) -> None:
        grid = np.full((7, 12), 100)
        grid[1:6] = 0
        route = find_route(grid, (3, 1), (3, 10))
        self.assertEqual({row for row, _ in route}, {3})

    def test_known_part_stops_before_unknown_ground(self) -> None:
        grid = np.full((3, 8), -1)
        grid[:, :4] = 0
        route = find_route(grid, (1, 0), (1, 7))
        self.assertEqual(route[known_part(grid, route)][1], 3)


if __name__ == "__main__":
    unittest.main()
