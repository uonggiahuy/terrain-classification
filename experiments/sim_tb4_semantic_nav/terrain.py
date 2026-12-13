"""Terrain relief: one continuous height field per scenario, cut into one mesh per region."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from src.simulation.semantic_mapping import label_at


def smooth_noise(shape: tuple[int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-variance Gaussian noise with correlation length ``sigma`` (cells)."""
    noise = gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
    return (noise - noise.mean()) / noise.std()


def height_field(cells: np.ndarray, names: list[str], relief: dict, seed: int) -> np.ndarray:
    """Node heights (m) for a ``cells`` label grid: rolling ground plus class-specific roughness.

    Roughness fades to zero at region borders, so neighbouring meshes meet without gaps.
    """
    step, shape = relief["step"], (cells.shape[0] + 1, cells.shape[1] + 1)
    rng = np.random.default_rng(seed)

    def octaves(layers: list) -> np.ndarray:
        return sum(std * smooth_noise(shape, sigma / step, rng) for sigma, std in layers)

    height = relief["base"] + octaves(relief["rolling"])
    for index, name in enumerate(names):
        padded = np.pad(cells == index, 1, mode="edge")
        # A node belongs to a class only if all four cells around it do.
        inside = padded[:-1, :-1] & padded[1:, :-1] & padded[:-1, 1:] & padded[1:, 1:]
        fade = np.clip(distance_transform_edt(inside) * step / relief["fade"], 0, 1)
        height += fade * octaves(relief["classes"][name])
    return height


def label_cells(world: dict, names: list[str], step: float) -> tuple[np.ndarray, np.ndarray]:
    """Class index and region index (0 = base, i = i-th region) of every mesh cell."""
    centers = (np.arange(round(world["size"] / step)) + 0.5) * step
    x, y = np.meshgrid(centers, centers)
    rects = [r["rect"] for r in world["regions"]]
    classes = [{"rect": r["rect"], "index": names.index(r["label"])} for r in world["regions"]]
    ids = [{"rect": rect, "index": i + 1} for i, rect in enumerate(rects)]
    return label_at(x, y, classes, names.index(world["base"])), label_at(x, y, ids, 0)


def write_mesh(path: Path, height: np.ndarray, mask: np.ndarray, step: float, period: float) -> None:
    """Write the cells in ``mask`` as an OBJ surface with smooth normals and metric UVs."""
    dy, dx = np.gradient(height, step)
    normal = np.stack([-dx, -dy, np.ones_like(height)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    row, col = np.nonzero(mask)
    width = height.shape[1]
    corner = row * width + col
    a, b, c, d = corner, corner + 1, corner + width + 1, corner + width
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    nodes, index = np.unique(triangles, return_inverse=True)
    index = index.reshape(-1, 3) + 1
    x, y = nodes % width * step, nodes // width * step
    with path.open("w") as handle:
        handle.write(f"o {path.stem}\n")
        np.savetxt(handle, np.column_stack([x, y, height.ravel()[nodes]]), "v %.4f %.4f %.5f")
        np.savetxt(handle, np.column_stack([x, y]) / period, "vt %.5f %.5f")
        np.savetxt(handle, normal.reshape(-1, 3)[nodes], "vn %.4f %.4f %.4f")
        np.savetxt(handle, np.repeat(index, 3, axis=1), "f " + " ".join(["%d/%d/%d"] * 3))
