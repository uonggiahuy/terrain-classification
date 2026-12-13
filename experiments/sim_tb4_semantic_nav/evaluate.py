"""Stage 4: join the three evaluation levels, plot trajectories and compare scenarios.

    python experiments/sim_tb4_semantic_nav/evaluate.py     # `ml` env

Uses the latest ``build_maps.py`` run of every scenario that has navigation trials.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import scenario  # noqa: E402

METRICS, FIGURES = ROOT / "results" / "metrics" / "simulation", ROOT / "results" / "figures"


def summarize(scores: dict, trials: pd.DataFrame) -> pd.DataFrame:
    """One row per map: patch scores, map scores and mean navigation outcome."""
    free = scores["config"]["map"]["free_class"]
    rows = []
    for name in ["ground_truth", *scores["models"]]:
        info = scores["models"].get(name, {"status": "reference"})
        row = {"map": name, "status": info["status"]}
        if info["status"] == "ok":
            l1, l2 = info["level1_patch"], info["level2_map"]
            row.update(patch_accuracy=l1["accuracy"], patch_macro_f1=l1["macro_f1"],
                       free_class_precision=l1["per_class"][free]["precision"],
                       free_class_recall=l1["per_class"][free]["recall"],
                       map_accuracy=l2["map_accuracy"], mean_iou=l2["mean_iou"], fp_rate=l2["fp_rate"],
                       fn_rate=l2["fn_rate"], coverage=l2["coverage"])
        runs = trials[trials["map"] == name]
        if len(runs):
            reached = runs[runs["success"] == 1]
            row.update(trials=len(runs), success_rate=runs["success"].mean(), violation_rate=runs["violated"].mean(),
                       violation_distance_m=runs["violation_distance_m"].mean(),
                       path_length_m=reached["path_length_m"].mean(), travel_time_s=reached["travel_time_s"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def draw_row(axes: np.ndarray, cfg: dict, labels: dict, free: int, tracks: Path, title: str) -> None:
    """Draw plan and driven path over the costmap of each map in ``labels``."""
    size, nav = cfg["world"]["size"], cfg["navigation"]
    for ax, (name, grid) in zip(axes, labels.items()):
        ax.imshow(grid == free, origin="lower", extent=[0, size, 0, size],
                  cmap=ListedColormap(["#e9c7c2", "#cfe3d2"]), vmin=0, vmax=1, interpolation="nearest")
        for i, path in enumerate(sorted(tracks.glob(f"{name}_[0-9]*.npz"))):
            data = np.load(path)
            if i == 0 and len(data["plan"]):
                ax.plot(*data["plan"].T, "--", color="#555555", lw=1.2, label="Nav2 initial plan")
            ax.plot(data["track"][:, 1], data["track"][:, 2], lw=1.5, color="#0b63e5", alpha=0.7,
                    label="driven (ground truth)" if i == 0 else None)
        for tag, pose in (("A", nav["start"]), ("B", nav["goal"])):
            ax.text(pose["x"], pose["y"], tag, color="white", ha="center", va="center", fontweight="bold",
                    bbox={"boxstyle": "circle", "fc": "#0b63e5", "ec": "white"})
        ax.set(title=f"{title}{name}", xlabel="x (m)", ylabel="y (m)", xlim=(0, size), ylim=(0, size))


def main() -> None:
    results = []
    for name in scenario.NAMES:
        _, gen = scenario.load(name)
        if not (gen / "latest_exp_id").exists():
            continue
        exp_id = (gen / "latest_exp_id").read_text().strip()
        if not (METRICS / exp_id / "navigation_trials.csv").exists():
            print(f"{name}: no navigation trials yet, skipped")
            continue
        scores = json.loads((METRICS / exp_id / "maps.json").read_text())
        trials = pd.read_csv(METRICS / exp_id / "navigation_trials.csv")
        summary = summarize(scores, trials)
        summary.to_csv(METRICS / exp_id / "summary.csv", index=False)
        print(f"\n== {name} ({exp_id})\n{summary.round(3).T.to_string()}")
        stored = np.load(gen / "maps" / "labels.npz")
        labels = {n: stored[n] for n in stored.files if n in set(trials["map"])}
        free = scores["class_names"].index(scores["config"]["map"]["free_class"])
        item = (scores["config"], labels, free, gen / "tracks" / exp_id)
        results.append((name, exp_id, summary, item))
        fig, axes = plt.subplots(1, len(labels), figsize=(4.6 * len(labels), 5), squeeze=False)
        draw_row(axes[0], *item, title="")
        axes[0, 0].legend(loc="lower right", fontsize=8)
        fig.suptitle("Trajectories over each semantic costmap (green = allowed, red = blocked)")
        fig.tight_layout()
        fig.savefig(FIGURES / exp_id / "trajectories.png", dpi=110)
        plt.close(fig)
    if len(results) < 2:
        return

    out, fig_dir = METRICS / "semantic_nav_comparison", FIGURES / "semantic_nav_comparison"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table = pd.concat([s.assign(scenario=n, exp_id=e) for n, e, s, _ in results])
    table = table[["scenario", *[c for c in table.columns if c not in ("scenario", "exp_id")], "exp_id"]]
    table.to_csv(out / "comparison.csv", index=False)
    cols = max(len(item[1]) for *_, item in results)
    fig, axes = plt.subplots(len(results), cols, figsize=(4.2 * cols, 4.4 * len(results)), squeeze=False)
    for row, (name, _, _, item) in zip(axes, results):
        draw_row(row, *item, title=f"{name}: ")
        for ax in row[len(item[1]):]:
            ax.axis("off")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Same planner, three scenarios (green = allowed, red = blocked)")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(fig_dir / "trajectories.png", dpi=90)


if __name__ == "__main__":
    main()
