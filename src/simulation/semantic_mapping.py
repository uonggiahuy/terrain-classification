"""Project terrain patch predictions onto a ground grid and score the resulting map.

Pure NumPy and simulator-independent: the same code serves Gazebo or a real robot
as long as images come with a camera pose. This is patch-level classification
projected to the ground plane, not pixel-level semantic segmentation.

Conventions: world x/y in metres; yaw about +z; the camera looks horizontally along
yaw; grids are indexed ``[row, col]`` with row 0 at the *lowest* y.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

UNKNOWN = -1


@dataclass(frozen=True)
class CameraModel:
    """Forward-looking pinhole camera at a fixed height above flat ground."""

    width: int
    height: int
    hfov_rad: float
    height_m: float

    @property
    def focal_px(self) -> float:
        return self.width / 2 / math.tan(self.hfov_rad / 2)

    def pixels_to_ground(self, u: np.ndarray, v: np.ndarray, x: float, y: float, yaw: float
                         ) -> tuple[np.ndarray, np.ndarray]:
        """Intersect pixel rays with the ground plane; ``v`` must lie below the horizon."""
        below = np.asarray(v, float) - self.height / 2
        if np.any(below <= 0):
            raise ValueError("Pixels at or above the horizon never meet the ground.")
        forward = self.height_m * self.focal_px / below
        left = -(np.asarray(u, float) - self.width / 2) / self.focal_px * forward
        c, s = math.cos(yaw), math.sin(yaw)
        return x + c * forward - s * left, y + s * forward + c * left


@dataclass(frozen=True)
class GridSpec:
    """Axis-aligned ground grid."""

    origin_x: float
    origin_y: float
    resolution: float
    cols: int
    rows: int

    def cells(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(row, col, inside)`` for world points."""
        col = np.floor((np.asarray(x) - self.origin_x) / self.resolution).astype(int)
        row = np.floor((np.asarray(y) - self.origin_y) / self.resolution).astype(int)
        return row, col, (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        """World x and y of every cell centre, each shaped ``(rows, cols)``."""
        return np.meshgrid(self.origin_x + (np.arange(self.cols) + 0.5) * self.resolution,
                           self.origin_y + (np.arange(self.rows) + 0.5) * self.resolution)


def patch_anchors(width: int, top_rows: list[int], stride: int, patch: int = 64) -> list[tuple[int, int]]:
    """Top-left ``(u, v)`` of every patch, row band by row band."""
    return [(u, v) for v in top_rows for u in range(0, width - patch + 1, stride)]


def patch_footprint(camera: CameraModel, anchor: tuple[int, int], x: float, y: float, yaw: float,
                    patch: int = 64, samples: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Ground points seen by a regular ``samples`` x ``samples`` sub-grid of patch pixels."""
    offs = (np.arange(samples) + 0.5) * patch / samples
    u, v = np.meshgrid(anchor[0] + offs, anchor[1] + offs)
    return camera.pixels_to_ground(u.ravel(), v.ravel(), x, y, yaw)


def label_at(x: np.ndarray, y: np.ndarray, regions: list[dict], base: int) -> np.ndarray:
    """Designed terrain index at world points; later rectangles override earlier ones."""
    out = np.full(np.shape(x), base, dtype=int)
    for region in regions:
        x0, y0, x1, y1 = region["rect"]
        out[(x >= x0) & (x < x1) & (y >= y0) & (y < y1)] = region["index"]
    return out


def accumulate_votes(votes: np.ndarray, grid: GridSpec, px: np.ndarray, py: np.ndarray, label: int) -> None:
    """Add one vote per ground sample for ``label`` into ``votes[rows, cols, classes]``."""
    row, col, ok = grid.cells(px, py)
    np.add.at(votes, (row[ok], col[ok], label), 1)


def map_from_votes(votes: np.ndarray) -> np.ndarray:
    """Majority label per cell; cells never observed stay ``UNKNOWN`` (never filled from truth)."""
    return np.where(votes.sum(axis=-1) > 0, votes.argmax(axis=-1), UNKNOWN)


def to_occupancy(labels: np.ndarray, free_index: int) -> np.ndarray:
    """Nav occupancy values: free terrain 0, other terrain 100, unobserved -1."""
    return np.where(labels == UNKNOWN, -1, np.where(labels == free_index, 0, 100)).astype(int)


def map_metrics(truth: np.ndarray, pred: np.ndarray, class_names: list[str], free_index: int) -> dict:
    """Score a predicted map on observed cells; ``coverage`` reports the observed share.

    FP = forbidden terrain opened as free; FN = free terrain blocked.
    """
    seen = pred != UNKNOWN
    t, p = truth[seen], pred[seen]
    k = len(class_names)
    cm = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - tp
    denom = cm.sum(0) + cm.sum(1)
    iou = np.divide(tp, union, out=np.full(k, np.nan), where=union > 0)
    f1 = np.divide(2 * tp, denom, out=np.full(k, np.nan), where=denom > 0)
    fp = int(((t != free_index) & (p == free_index)).sum())
    fn = int(((t == free_index) & (p != free_index)).sum())
    return {
        "coverage": float(seen.mean()), "map_accuracy": float((t == p).mean()) if t.size else None,
        "macro_f1": float(np.nanmean(f1)) if t.size else None,
        "mean_iou": float(np.nanmean(iou)) if t.size else None,
        "iou": {n: None if np.isnan(v) else float(v) for n, v in zip(class_names, iou)},
        "fp_cells": fp, "fn_cells": fn,
        "fp_rate": fp / max(1, int((t != free_index).sum())),
        "fn_rate": fn / max(1, int((t == free_index).sum())),
        "confusion_matrix": cm.tolist(),
    }
