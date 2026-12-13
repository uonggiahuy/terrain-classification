"""Build ground textures for the TB4 terrain-gate world from RUGD *test-split* patches.

Patches carry their position (``x``, ``y``) inside the source frame, so adjacent
patches of one class from the same frame are re-assembled into seamless ``block`` x
``block`` regions (real contiguous pixels, no 64 px seams). Each texture is a
``grid`` x ``grid`` arrangement of such blocks taken from different frames.

The test split holds almost only asphalt for ``hard_surface`` (1 concrete patch), so
the outer ground and the hard_surface square both use test asphalt drawn from
*disjoint* patches. ``concrete_val`` (optional) comes from the validation split, which
was unseen in training but used for model selection, and is flagged as such.

Run with the ``ml`` environment from the repository root:
    python experiments/sim_tb4_terrain_gate/make_textures.py
Outputs go to ``experiments/sim_tb4_terrain_gate/generated/textures/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "rugd_hard_surface_data"
PATCH = 64

# texture name -> (split, label, original_label or None). Textures drawn from the same
# pool get disjoint patches.
TEXTURES = {
    "asphalt": ("test", "hard_surface", "asphalt"),        # outer ground
    "hard_surface": ("test", "hard_surface", "asphalt"),   # square, disjoint from outer
    "grass": ("test", "grass", None),
    "gravel": ("test", "gravel", None),
    "mulch": ("test", "mulch", None),
    "concrete_val": ("val", "hard_surface", "concrete"),   # optional, validation split
}


def find_blocks(pool: pd.DataFrame, block: int) -> list[list[str]]:
    """All ``block`` x ``block`` grids of same-class patches inside one frame (row-major paths)."""
    found = []
    for _, frame in pool.groupby("frame"):
        cells = dict(zip(zip(frame["x"], frame["y"]), frame["patch_path"]))
        for (x, y) in cells:
            paths = [cells.get((x + PATCH * i, y + PATCH * j)) for j in range(block) for i in range(block)]
            if all(paths):
                found.append(paths)
    return found


def pick_disjoint(blocks: list[list[str]], n: int, used: set[str], rng: np.random.Generator) -> list[list[str]]:
    """Greedily pick up to ``n`` blocks sharing no patch with each other or with ``used``."""
    chosen = []
    for idx in rng.permutation(len(blocks)):
        paths = blocks[idx]
        if used.isdisjoint(paths):
            chosen.append(paths)
            used.update(paths)
            if len(chosen) == n:
                break
    return chosen


def render_block(paths: list[str], block: int) -> Image.Image:
    img = Image.new("RGB", (PATCH * block, PATCH * block))
    for k, rel in enumerate(paths):
        img.paste(Image.open(DATASET / rel).convert("RGB"), ((k % block) * PATCH, (k // block) * PATCH))
    return img


def build(out_dir: Path, block: int, grid: int, variants: int, min_purity: float, seed: int) -> dict:
    manifest = pd.read_csv(DATASET / "manifest.csv")
    manifest = manifest[manifest["purity"] >= min_purity]
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    summary = {}
    for name, (split, label, original) in TEXTURES.items():
        pool = manifest[(manifest["split"] == split) & (manifest["label"] == label)]
        if original is not None:
            pool = pool[pool["original_label"] == original]
        blocks = pick_disjoint(find_blocks(pool, block), grid * grid * variants, used, rng)
        n_var = len(blocks) // (grid * grid)  # fewer variants if the pool is small
        if n_var == 0:
            print(f"{name:12s} SKIPPED: only {len(blocks)} seamless {block}x{block} blocks in {split}")
            continue
        size = PATCH * block * grid
        files = []
        for v in range(n_var):
            canvas = Image.new("RGB", (size, size))
            for k, paths in enumerate(blocks[v * grid * grid:(v + 1) * grid * grid]):
                canvas.paste(render_block(paths, block), ((k % grid) * PATCH * block, (k // grid) * PATCH * block))
            path = out_dir / f"{name}_{v}.png"
            canvas.save(path)
            files.append(path.name)
        frames = sorted({p.rsplit("/", 1)[-1].rsplit("_x", 1)[0] for b in blocks for p in b})
        summary[name] = {"split": split, "label": label, "original_label": original, "files": files,
                         "frames": frames}
        print(f"{name:12s} {n_var} x {size}px, {grid * grid} seamless {block}x{block} blocks each "
              f"({len(frames)} {split} frames)")
    meta = {"block": block, "grid": grid, "variants": variants, "min_purity": min_purity,
            "seed": seed, "texture_px": PATCH * block * grid, "textures": summary}
    (out_dir / "textures.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "generated" / "textures")
    parser.add_argument("--block", type=int, default=3, help="patches per seamless block side")
    parser.add_argument("--grid", type=int, default=2, help="blocks per texture side")
    parser.add_argument("--variants", type=int, default=4, help="distinct textures per terrain")
    parser.add_argument("--min-purity", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.out, args.block, args.grid, args.variants, args.min_purity, args.seed)


if __name__ == "__main__":
    main()
