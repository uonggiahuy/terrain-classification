"""Plots for real measurements only: confusion matrices and hyperparameter studies.

Functions return the Matplotlib figure; pass ``save_path`` to write a PNG under
``results/figures/<run_id>/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    class_names: Sequence[str],
    title: str = "Confusion matrix",
    normalize: bool = True,
    save_path: str | Path | None = None,
):
    """Draw a confusion matrix (rows = true, columns = predicted)."""
    import matplotlib.pyplot as plt

    counts = np.asarray(matrix, dtype=float)
    values = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None) if normalize else counts
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            text = f"{values[i, j]:.2f}\n({int(counts[i, j])})" if normalize else f"{int(counts[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7,
                    color="white" if values[i, j] > 0.5 * values.max() else "black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_param_study(
    rows: list[dict[str, Any]],
    x: str,
    y: str = "val_macro_f1",
    hue: str | None = None,
    title: str | None = None,
    log_x: bool = False,
    save_path: str | Path | None = None,
):
    """Line plot of a validation score against one hyperparameter, grouped by ``hue``."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    groups: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row.get(hue) if hue else "all", []).append(row)
    for key, items in groups.items():
        items = sorted(items, key=lambda r: _sort_key(r[x]))
        xs = [str(r[x]) if not log_x else r[x] for r in items]
        ax.plot(xs, [r[y] for r in items], marker="o", label=f"{hue}={key}" if hue else None)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"{y} vs {x}")
    ax.grid(alpha=0.3)
    if hue:
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_bar(values: dict[str, float], title: str, xlabel: str, save_path: str | Path | None = None):
    """Horizontal bar chart, e.g. feature importance per descriptor group."""
    import matplotlib.pyplot as plt

    names = list(values)[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(names) + 1.2))
    ax.barh(names, [values[n] for n in names])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def _sort_key(value: Any) -> tuple[int, Any]:
    """Sort numbers before strings and ``None`` last."""
    if value is None:
        return (2, 0)
    return (0, value) if isinstance(value, (int, float)) else (1, str(value))


def _save(fig, save_path: str | Path | None) -> None:
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
