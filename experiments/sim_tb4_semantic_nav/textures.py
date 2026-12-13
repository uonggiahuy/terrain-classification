"""Seamless terrain textures quilted from RUGD *test-split* patches.

Source blocks are chosen by colour (nearest the class median), never by model output.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim_tb4_terrain_gate"))
import make_textures as gate_textures  # noqa: E402


def source_blocks(label: str, count: int, block: int = 3) -> tuple[list[np.ndarray], list[str]]:
    """Contiguous test-split blocks with colour nearest the class median, one per frame."""
    manifest = pd.read_csv(gate_textures.DATASET / "manifest.csv")
    pool = manifest[(manifest["split"] == "test") & (manifest["label"] == label)
                    & (manifest["purity"] >= 0.99)]  # keep other terrain out of the texture
    if label == "hard_surface":
        pool = pool[pool["original_label"] == "asphalt"]
    by_frame = {}
    for paths in gate_textures.find_blocks(pool, block):
        by_frame.setdefault(Path(paths[0]).name.rsplit("_x", 1)[0], paths)
    images = {f: np.asarray(gate_textures.render_block(p, block), float) for f, p in by_frame.items()}
    means = {f: im.mean((0, 1)) for f, im in images.items()}
    median = np.median(list(means.values()), axis=0)
    chosen = sorted(images, key=lambda f: float(np.linalg.norm(means[f] - median)))[:count]
    return [images[f] for f in chosen], chosen


def min_cut(error: np.ndarray) -> np.ndarray:
    """Boolean mask (True = keep the new piece) right of the cheapest top-to-bottom seam."""
    cost = error.copy()
    for i in range(1, len(cost)):
        prev = np.pad(cost[i - 1], 1, constant_values=np.inf)
        cost[i] += np.minimum(np.minimum(prev[:-2], prev[1:-1]), prev[2:])
    mask = np.zeros_like(error, bool)
    j = int(cost[-1].argmin())
    for i in range(len(cost) - 1, -1, -1):
        mask[i, j:] = True
        if i:
            lo = max(0, j - 1)
            j = lo + int(cost[i - 1, lo:j + 2].argmin())
    return mask


def quilt(sources: list[np.ndarray], size: int, rng: np.random.Generator,
          piece: int = 96, overlap: int = 32, candidates: int = 300) -> np.ndarray:
    """Image quilting on a torus: the result repeats without visible edges."""
    step = piece - overlap
    n = size // step
    if n * step != size:
        raise ValueError(f"texture size must be a multiple of {step}")
    canvas = np.zeros((size, size, 3))
    filled = np.zeros((size, size), bool)
    for iy in range(n):
        for ix in range(n):
            rows = np.arange(iy * step, iy * step + piece) % size
            cols = np.arange(ix * step, ix * step + piece) % size
            old, known = canvas[np.ix_(rows, cols)], filled[np.ix_(rows, cols)]
            options = []
            for _ in range(candidates):
                src = sources[rng.integers(len(sources))]
                r, c = rng.integers(src.shape[0] - piece + 1), rng.integers(src.shape[1] - piece + 1)
                options.append(src[r:r + piece, c:c + piece])
            costs = [float((((o - old) ** 2).sum(-1) * known).sum()) for o in options]
            good = np.flatnonzero(np.array(costs) <= 1.1 * min(costs) + 1e-9)
            new = options[rng.choice(good)]
            err = ((new - old) ** 2).sum(-1)
            keep = np.ones((piece, piece), bool)
            if known[overlap:-overlap, :overlap].any():
                keep[:, :overlap] &= min_cut(err[:, :overlap])
            if known[overlap:-overlap, -overlap:].any():
                keep[:, -overlap:] &= min_cut(err[:, -overlap:][:, ::-1])[:, ::-1]
            if known[:overlap, overlap:-overlap].any():
                keep[:overlap] &= min_cut(err[:overlap].T).T
            if known[-overlap:, overlap:-overlap].any():
                keep[-overlap:] &= min_cut(err[-overlap:][::-1].T).T[::-1]
            keep |= ~known
            canvas[np.ix_(rows, cols)] = np.where(keep[..., None], new, old)
            filled[np.ix_(rows, cols)] = True
    return canvas.round().astype(np.uint8)


def build_textures(cfg: dict, class_names: list[str], tex_dir: Path) -> dict[str, list[str]]:
    """Write one periodic texture per class; return the RUGD frames each one came from."""
    world, frames = cfg["world"], {}
    tex_dir.mkdir(parents=True, exist_ok=True)
    period_px = round(world["texture_period"] * world["px_per_m"])
    for i, label in enumerate(class_names):
        sources, frames[label] = source_blocks(label, world["texture_sources"])
        Image.fromarray(quilt(sources, period_px, np.random.default_rng([cfg["seed"], i]))).save(
            tex_dir / f"{label}.png")
        print(f"texture {label}: {len(sources)} test frames", flush=True)
    return frames
