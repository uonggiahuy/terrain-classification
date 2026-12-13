"""Put the robot on A as soon as it spawns, remove its dock and aim the Gazebo window at the map.

Usage: prepare_world.py <scenario>. Called by ``run_navigation.sh`` while the controllers start.
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "ros")]
import scenario  # noqa: E402
from capture import teleport  # noqa: E402


def ign(*args: str) -> str:
    return subprocess.run(["ign", *args], capture_output=True, text=True).stdout


def main() -> None:
    cfg, gen = scenario.load(sys.argv[1])
    start, size = cfg["navigation"]["start"], cfg["world"]["size"]
    deadline = time.monotonic() + 60
    while "turtlebot4" not in ign("model", "--list"):
        if time.monotonic() > deadline:
            raise TimeoutError("the TurtleBot 4 never spawned")
        time.sleep(1)
    ground, normal = scenario.ground_pose(np.load(gen / "height.npy"), cfg["relief"]["step"], start["x"], start["y"])
    teleport("semantic_nav", "turtlebot4", start["x"], start["y"], ground + 0.02, start["yaw"], normal)
    ign("service", "-s", "/world/semantic_nav/remove", "--reqtype", "ignition.msgs.Entity", "--reptype",
        "ignition.msgs.Boolean", "--timeout", "3000", "--req", 'name: "standard_dock", type: MODEL')
    if "/gui/move_to/pose" in ign("service", "-l"):
        ign("service", "-s", "/gui/move_to/pose", "--reqtype", "ignition.msgs.GUICamera", "--reptype",
            "ignition.msgs.Boolean", "--timeout", "3000", "--req",
            f"pose: {{position: {{x: {-0.15 * size}, y: {1.2 * size}, z: {0.55 * size}}}, "
            "orientation: {x: 0.0986, y: 0.2269, z: -0.3862, w: 0.8885}}")


if __name__ == "__main__":
    main()
