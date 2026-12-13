"""Scenario configuration and terrain height lookups (NumPy only; shared with the ROS scripts)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
NAMES = ["road", "trail", "dusk"]  # files in scenarios/


def load(name: str) -> tuple[dict, Path]:
    """Return ``(config, generated directory)``; scenario sections extend ``config.yaml``."""
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    for section, values in yaml.safe_load((HERE / "scenarios" / f"{name}.yaml").read_text()).items():
        cfg[section] = {**cfg[section], **values} if isinstance(cfg.get(section), dict) else values
    cfg["scenario"] = name
    return cfg, HERE / "generated" / name


def ground_pose(height: np.ndarray, step: float, x: float, y: float, radius: float = 0.17
                ) -> tuple[float, tuple[float, float, float]]:
    """Height and unit normal of the plane fitted to the terrain under a robot-sized disc."""
    gx, gy = np.meshgrid(*[np.arange(n) * step for n in height.shape[::-1]])
    near = np.hypot(gx - x, gy - y) <= radius
    plane = np.column_stack([gx[near] - x, gy[near] - y, np.ones(near.sum())])
    a, b, c = np.linalg.lstsq(plane, height[near], rcond=None)[0]
    n = np.array([-a, -b, 1.0]) / np.sqrt(a * a + b * b + 1)
    return float(c), tuple(n)
