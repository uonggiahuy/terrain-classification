"""Stage 2: one semantic map per model from the shared capture, scored against truth.

Every model sees exactly the same patches through ``src.inference.TerrainClassifier``.
Models whose weights are not on this machine are recorded as skipped, never faked. Patch labels used for level-1 scores come from the
world design; they are not used to build any predicted map.

    python experiments/sim_tb4_semantic_nav/build_maps.py [--scenario NAME] [--exp-id ID]   # `ml` env

Writes ``results/metrics/simulation/<exp_id>/`` (scores), ``results/figures/<exp_id>/``
and Nav2 map files under ``generated/<scenario>/maps/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
import scenario  # noqa: E402
from src.evaluation.metrics import classification_metrics  # noqa: E402
from src.inference import TerrainClassifier  # noqa: E402
from src.simulation import semantic_mapping as sm  # noqa: E402

COLORS = {"grass": "#72914f", "gravel": "#a8a39a", "hard_surface": "#57606b", "mulch": "#8a5c44"}


def classify(model: str, patches: np.ndarray) -> tuple[np.ndarray, dict]:
    """Class names from the shared ``TerrainClassifier``, plus what produced them."""
    classifier = TerrainClassifier(model, device="auto")
    results = classifier.predict_batch(patches)
    artifacts = {k: str(Path(v).relative_to(ROOT)) for k, v in classifier.artifact_paths.items() if v}
    info = {"artifacts": artifacts, "device": str(classifier.device)}
    if model == "adaptive_ensemble":
        info["early_exit_rate"] = float(np.mean([r["early_exit"] for r in results]))
    return np.array([r["class_name"] for r in results]), info


def write_nav2_map(labels: np.ndarray, free: int, resolution: float, name: str, map_dir: Path) -> None:
    """Write a map_server PGM/YAML pair: allowed terrain free, other blocked, unseen unknown."""
    occupancy = sm.to_occupancy(labels, free)
    pixels = np.select([occupancy == 0, occupancy == 100], [254, 0], 205).astype(np.uint8)
    map_dir.mkdir(exist_ok=True)
    Image.fromarray(pixels[::-1]).save(map_dir / f"{name}.pgm")
    (map_dir / f"{name}.yaml").write_text(yaml.safe_dump({
        "image": f"{name}.pgm", "resolution": resolution, "origin": [0.0, 0.0, 0.0], "negate": 0,
        "occupied_thresh": 0.65, "free_thresh": 0.196, "mode": "trinary"}))


def plot_maps(maps: dict[str, np.ndarray], names: list[str], free: int, cfg: dict, fig_dir: Path) -> None:
    """Top row: terrain labels. Bottom row: free/blocked agreement with FP and FN cells."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    truth, size, nav = maps["ground_truth"], cfg["world"]["size"], cfg["navigation"]
    terrain = ListedColormap(["#ffffff"] + [COLORS[n] for n in names])
    errors = ListedColormap(["#ffffff", "#8fb996", "#d98880", "#f0b323", "#6f42c1"])
    fig, axes = plt.subplots(2, len(maps), figsize=(4.2 * len(maps), 9), squeeze=False)
    for j, (name, pred) in enumerate(maps.items()):
        t, p = truth == free, pred == free
        state = np.select([pred == sm.UNKNOWN, t & p, ~t & ~p, ~t & p], [0, 1, 2, 3], 4)
        for ax, data, cmap, top in ((axes[0, j], pred + 1, terrain, 4), (axes[1, j], state, errors, 4)):
            ax.imshow(data, origin="lower", extent=[0, size, 0, size], cmap=cmap, vmin=0, vmax=top,
                      interpolation="nearest")
            for tag, pose in (("A", nav["start"]), ("B", nav["goal"])):
                ax.text(pose["x"], pose["y"], tag, color="white", ha="center", va="center", fontweight="bold",
                        bbox={"boxstyle": "circle", "fc": "#0b63e5", "ec": "white"})
            ax.set_xlabel("x (m)")
        axes[0, j].set_title(name)
    axes[0, 0].set_ylabel("Semantic map\ny (m)")
    axes[1, 0].set_ylabel("Costmap vs ground truth\ny (m)")
    fig.legend(handles=[Patch(color=COLORS[n], label=n) for n in names] + [
        Patch(color="#8fb996", label="free, correct"), Patch(color="#d98880", label="blocked, correct"),
        Patch(color="#f0b323", label="FP: forbidden opened"), Patch(color="#6f42c1", label="FN: allowed blocked")],
        loc="lower center", ncol=8, frameon=False)
    fig.suptitle(f"{cfg['title']} (allowed: {cfg['map']['free_class']}) - patch-level classification projected to the ground")
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "semantic_maps.png", dpi=110)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=scenario.NAMES, default="road")
    parser.add_argument("--exp-id", default=None)
    args = parser.parse_args()
    exp_id = args.exp_id or datetime.now().strftime(f"semantic_nav_{args.scenario}_%Y%m%d-%H%M%S")
    cfg, gen = scenario.load(args.scenario)
    layout = json.loads((gen / "layout.json").read_text())
    names, regions = layout["class_names"], layout["regions"]
    base, free = names.index(cfg["world"]["base"]), names.index(cfg["map"]["free_class"])
    size, res = cfg["world"]["size"], cfg["map"]["resolution"]
    grid = sm.GridSpec(0.0, 0.0, res, round(size / res), round(size / res))
    camera = sm.CameraModel(**cfg["camera"])
    anchors = sm.patch_anchors(camera.width, cfg["patches"]["top_rows"], cfg["patches"]["stride"])
    out = ROOT / "results" / "metrics" / "simulation" / exp_id
    out.mkdir(parents=True, exist_ok=False)

    poses = list(csv.DictReader((gen / "capture" / "poses.csv").open()))
    expected = round(size / cfg["capture"]["spacing"]) ** 2 * cfg["capture"]["headings"]
    if len(poses) != expected:
        raise RuntimeError(f"Capture incomplete: {len(poses)}/{expected} images")
    patches, footprints, truth, purity = [], [], [], []
    for pose in poses:
        rgb = np.asarray(Image.open(gen / "capture" / "images" / pose["image"]).convert("RGB"))
        for u, v in anchors:
            gx, gy = sm.patch_footprint(camera, (u, v), float(pose["x"]), float(pose["y"]), float(pose["yaw"]))
            if gx.min() < 0 or gy.min() < 0 or gx.max() >= size or gy.max() >= size:
                continue  # looks past the map edge
            counts = np.bincount(sm.label_at(gx, gy, regions, base), minlength=len(names))
            patches.append(rgb[v:v + 64, u:u + 64])
            footprints.append((gx, gy))
            truth.append(counts.argmax())
            purity.append(counts.max() / counts.sum())
    patches, truth, pure = np.stack(patches), np.array(truth), np.array(purity) >= cfg["patches"]["purity"]
    print(f"{len(poses)} images, {len(patches)} patches ({pure.sum()} pure)", flush=True)

    maps = {"ground_truth": sm.label_at(*grid.centers(), regions, base)}
    write_nav2_map(maps["ground_truth"], free, res, "ground_truth", gen / "maps")
    summary = {"exp_id": exp_id, "created": datetime.now(timezone.utc).isoformat(), "config": cfg,
               "class_names": names, "images": len(poses), "patches": len(patches),
               "pure_patches": int(pure.sum()), "models": {}}
    truth_names = np.array(names)[truth]
    for model in cfg["models"]:
        start = time.perf_counter()
        try:
            pred_names, info = classify(model, patches)
        except FileNotFoundError as error:
            summary["models"][model] = {"status": "skipped", "reason": str(error)}
            print(f"{model:17s} SKIPPED: {error}")
            continue
        seconds = time.perf_counter() - start
        pred = np.array([names.index(n) for n in pred_names])
        votes = np.zeros((grid.rows, grid.cols, len(names)), int)
        for (gx, gy), label in zip(footprints, pred):
            sm.accumulate_votes(votes, grid, gx, gy, label)
        maps[model] = sm.map_from_votes(votes)
        write_nav2_map(maps[model], free, res, model, gen / "maps")
        level1 = classification_metrics(truth_names[pure], pred_names[pure], names)
        level2 = sm.map_metrics(maps["ground_truth"], maps[model], names, free)
        summary["models"][model] = {"status": "ok", **info, "seconds": seconds,
                                    "level1_patch": level1, "level2_map": level2}
        print(f"{model:17s} patch acc {level1['accuracy']:.3f} F1 {level1['macro_f1']:.3f} | map acc "
              f"{level2['map_accuracy']:.3f} mIoU {level2['mean_iou']:.3f} FP {level2['fp_rate']:.3f} "
              f"FN {level2['fn_rate']:.3f} coverage {level2['coverage']:.3f}", flush=True)
    np.savez_compressed(gen / "maps" / "labels.npz", **maps)
    (out / "maps.json").write_text(json.dumps(summary, indent=2, default=float))
    plot_maps(maps, names, free, cfg, ROOT / "results" / "figures" / exp_id)
    (gen / "latest_exp_id").write_text(exp_id)
    print("exp_id:", exp_id)


if __name__ == "__main__":
    main()
