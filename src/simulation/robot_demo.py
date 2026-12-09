"""TODO / Not Implemented: End-to-end NVIDIA Isaac Sim robot camera terrain demo entrypoint."""

from __future__ import annotations

from pathlib import Path


def run_robot_terrain_demo(config_path: str | Path = Path("configs/simulation.yaml")) -> None:
    """TODO: Load simulation config, connect camera adapter, run classification, and log FPS.

    Prerequisites before implementation:
    1. Verify installed NVIDIA Isaac Sim version and separate Python environment if needed.
    2. Confirm robot USD asset and camera prim path in configs/simulation.yaml.
    3. Complete component model training and src/inference/realtime_predictor.py.
    """
    raise NotImplementedError(
        f"TODO: Isaac Sim robot demo is not implemented yet (config: {config_path})."
    )
