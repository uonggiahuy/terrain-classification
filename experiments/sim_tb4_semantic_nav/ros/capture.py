"""Stage 1: teleport a camera rig over a grid and save one shared RGB + pose dataset.

The rig carries one camera per heading with the TB4 OAK-D intrinsics and mounting
height, so one teleport yields every heading. The rig follows the terrain height and slope like the robot. Run via ``run_capture.sh`` (ROS Python).
Output: ``generated/<scenario>/capture/images/*.png`` and ``poses.csv``; shared by every model.
"""

import csv
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import scenario  # noqa: E402

SETTLE_FRAMES = 3  # frames skipped after a teleport so no image predates the move


def teleport(world: str, model: str, x: float, y: float, z: float, yaw: float = 0.0,
             normal: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> None:
    """Place a model at a pose, its z axis along ``normal``; raises if Gazebo refuses."""
    # Quaternion product: tilt(z -> normal) * yaw
    norm = math.sqrt(2 * (1 + normal[2]))
    tw, tx, ty = norm / 2, -normal[1] / norm, normal[0] / norm
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    req = (f'name: "{model}", position: {{x: {x}, y: {y}, z: {z}}}, orientation: '
           f'{{w: {tw * c}, x: {tx * c + ty * s}, y: {ty * c - tx * s}, z: {tw * s}}}')
    for _ in range(3):
        res = subprocess.run(["ign", "service", "-s", f"/world/{world}/set_pose", "--reqtype", "ignition.msgs.Pose",
                              "--reptype", "ignition.msgs.Boolean", "--timeout", "3000", "--req", req],
                             capture_output=True, text=True)
        if "data: true" in res.stdout:
            return
    raise RuntimeError(f"set_pose failed: {res.stdout} {res.stderr}")


def to_picture(msg: Image) -> PILImage.Image:
    """Convert a ROS RGB image to PIL."""
    assert msg.encoding == "rgb8", msg.encoding
    rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    return PILImage.fromarray(rgb.reshape(msg.height, msg.width, 3))


def main() -> None:
    cfg, gen = scenario.load(sys.argv[1])
    n_head, spacing = cfg["capture"]["headings"], cfg["capture"]["spacing"]
    height, step = np.load(gen / "height.npy"), cfg["relief"]["step"]
    out = gen / "capture"
    (out / "images").mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node("semantic_capture")
    latest: dict[int, tuple[float, Image]] = {}

    def on_image(msg: Image, i: int) -> None:
        latest[i] = (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, msg)

    for i in range(n_head):
        node.create_subscription(Image, f"/rig/cam_{i}", lambda m, i=i: on_image(m, i), qos_profile_sensor_data)

    def on_overview(msg: Image, path: Path) -> None:
        if not path.exists():
            to_picture(msg).save(path)

    for view in ("overview", "overview_3d"):  # documentation pictures; never fed to a model
        node.create_subscription(Image, f"/{view}", lambda m, p=gen / f"{view}.png": on_overview(m, p),
                                 qos_profile_sensor_data)

    def wait(minimum: float) -> None:
        end = time.monotonic() + 30
        while len(latest) < n_head or min(t for t, _ in latest.values()) < minimum:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() > end:
                raise TimeoutError("camera rig stopped publishing")

    wait(0.0)
    n = round(cfg["world"]["size"] / spacing)
    start = time.monotonic()
    with (out / "poses.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "x", "y", "yaw", "sim_time"])
        for iy in range(n):
            for ix in range(n):
                x, y = (ix + 0.5) * spacing, (iy + 0.5) * spacing
                ground, normal = scenario.ground_pose(height, step, x, y)
                teleport("semantic_capture", "rig", x, y, ground + cfg["camera"]["height_m"], normal=normal)
                drain = time.monotonic() + 0.05  # flush queued messages before reading the clock
                while time.monotonic() < drain:
                    rclpy.spin_once(node, timeout_sec=0.01)
                wait(max(t for t, _ in latest.values()) + SETTLE_FRAMES * 0.1 - 0.01)
                for i in range(n_head):
                    stamp, msg = latest[i]
                    name = f"x{ix:02d}_y{iy:02d}_h{i}.png"
                    to_picture(msg).save(out / "images" / name)
                    writer.writerow([name, x, y, 2 * math.pi * i / n_head, stamp])
            print(f"row {iy + 1}/{n}  {time.monotonic() - start:.0f}s", flush=True)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
