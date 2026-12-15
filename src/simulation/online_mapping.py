"""Grow a semantic ground map from a moving camera, one classified frame at a time.

Pure NumPy and simulator-independent, like ``semantic_mapping``. The map starts unknown
and only camera predictions ever fill it; ground truth is never used here.
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_left
from collections import deque

import numpy as np

from .semantic_mapping import UNKNOWN, CameraModel, GridSpec, patch_anchors, patch_footprint, to_occupancy


class PoseBuffer:
    """Recent planar poses, interpolated at the time stamp of an image."""

    def __init__(self, maxlen: int = 400) -> None:
        self._poses: deque[tuple[float, float, float, float]] = deque(maxlen=maxlen)

    def add(self, stamp: float, x: float, y: float, yaw: float) -> None:
        if self._poses and stamp <= self._poses[-1][0]:
            return
        self._poses.append((stamp, x, y, yaw))

    def at(self, stamp: float, tolerance: float = 0.1) -> tuple[float, float, float] | None:
        """Pose at ``stamp``; None when the buffer does not cover it within ``tolerance`` seconds."""
        poses = list(self._poses)
        if not poses or stamp < poses[0][0] - tolerance or stamp > poses[-1][0] + tolerance:
            return None
        i = bisect_left([p[0] for p in poses], stamp)
        if i == 0 or i == len(poses):
            return poses[min(i, len(poses) - 1)][1:]
        (t0, x0, y0, a0), (t1, x1, y1, a1) = poses[i - 1], poses[i]
        w = (stamp - t0) / (t1 - t0)
        turn = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
        return x0 + w * (x1 - x0), y0 + w * (y1 - y0), a0 + w * turn


class OnlineSemanticMap:
    """Weighted-vote terrain grid updated frame by frame.

    A moving robot sees most cells from one side only, so votes are more careful than in the
    offline map: each patch votes with its central half (its label says little about its rim),
    near ground counts more than far ground, and frames from an unchanged pose are ignored.
    """

    def __init__(self, camera: CameraModel, grid: GridSpec, n_classes: int, top_rows: list[int], stride: int,
                 camera_forward_m: float = 0.0, min_weight: float = 8.0, patch: int = 64) -> None:
        self.camera, self.grid, self.min_weight, self.patch = camera, grid, min_weight, patch
        self.camera_forward_m = camera_forward_m
        self.anchors = patch_anchors(camera.width, top_rows, stride, patch)
        self.votes = np.zeros((grid.rows, grid.cols, n_classes))
        self.visited = np.zeros((grid.rows, grid.cols), bool)
        self._last: tuple[float, float, float] | None = None

    def patches(self, image: np.ndarray) -> np.ndarray:
        """All RGB patches of one frame, in anchor order."""
        return np.stack([image[v:v + self.patch, u:u + self.patch] for u, v in self.anchors])

    def add_frame(self, labels: np.ndarray, pose: tuple[float, float, float]) -> int:
        """Project one frame of patch labels from the robot ``pose``; returns the patches used.

        Patches that look beyond the map edge are dropped, as in the offline experiment.
        """
        x, y, yaw = pose
        if self._last is not None:
            x0, y0, yaw0 = self._last
            turn = abs(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0)))
            if math.hypot(x - x0, y - y0) < 0.02 and turn < 0.03:
                return 0
        self._last = pose
        x, y = x + self.camera_forward_m * math.cos(yaw), y + self.camera_forward_m * math.sin(yaw)
        used, quarter = 0, self.patch // 4
        for (u, v), label in zip(self.anchors, labels):
            if not self.grid.cells(*patch_footprint(self.camera, (u, v), x, y, yaw, self.patch))[2].all():
                continue
            px, py = patch_footprint(self.camera, (u + quarter, v + quarter), x, y, yaw, self.patch // 2)
            row, col, _ = self.grid.cells(px, py)
            weight = np.minimum(1.0, (0.5 / np.hypot(px - x, py - y)) ** 2)
            np.add.at(self.votes, (row, col, int(label)), weight)
            used += 1
        return used

    def labels(self) -> np.ndarray:
        """Terrain index per cell; ``UNKNOWN`` until enough observations have hit it."""
        return np.where(self.votes.sum(axis=-1) >= self.min_weight, self.votes.argmax(axis=-1), UNKNOWN)

    def mark_visited(self, x: float, y: float, radius: float) -> None:
        """The camera cannot see the ground right around the robot, but the robot is standing on it."""
        cx, cy = self.grid.centers()
        self.visited |= np.hypot(cx - x, cy - y) <= radius

    def occupancy(self, free_class: int) -> np.ndarray:
        """Navigation grid: 0 drivable, 100 forbidden, -1 not observed yet.

        Visited ground counts as drivable only while no observation says otherwise.
        """
        occupancy = to_occupancy(self.labels(), free_class)
        occupancy[(occupancy < 0) & self.visited] = 0
        return occupancy


def find_route(occupancy: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
               unknown_cost: float = 3.0, border_cost: float = 6.0) -> list[tuple[int, int]] | None:
    """Cheapest ``(row, col)`` route that never enters a forbidden cell; None when there is none.

    Unknown cells are allowed but cost more, so the route is the best guess given what has been seen.
    Cells beside forbidden ones also cost more, which keeps the route in the middle of a road.
    """
    rows, cols = occupancy.shape
    forbidden = occupancy == 100
    padded, border = np.pad(forbidden, 1), np.zeros_like(forbidden)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            border |= padded[dr:dr + rows, dc:dc + cols]
    cost = 1.0 + (unknown_cost - 1.0) * (occupancy < 0) + border_cost * border
    if forbidden[goal]:
        return None
    best, parent, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        total, cell = heapq.heappop(queue)
        if cell == goal:
            route = [cell]
            while route[-1] != start:
                route.append(parent[route[-1]])
            return route[::-1]
        if total > best[cell]:
            continue
        r, c = cell
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            n = (r + dr, c + dc)
            if not (0 <= n[0] < rows and 0 <= n[1] < cols) or forbidden[n]:
                continue
            if dr and dc and (forbidden[r, n[1]] or forbidden[n[0], c]):
                continue  # no cutting across the corner of forbidden terrain
            value = total + cost[n] * math.hypot(dr, dc)
            if value < best.get(n, math.inf):
                best[n], parent[n] = value, cell
                heapq.heappush(queue, (value, n))
    return None


def known_part(occupancy: np.ndarray, route: list[tuple[int, int]]) -> int:
    """Index of the last route cell before the first unobserved one."""
    for i, cell in enumerate(route):
        if occupancy[cell] < 0:
            return max(i - 1, 0)
    return len(route) - 1
