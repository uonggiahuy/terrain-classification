"""P0 probe: measure camera rate, encoding, real-time factor and camera height; save one frame.

Run with the ROS Python (system 3.10) after sourcing /opt/ros/humble/setup.bash:
    python3 experiments/sim_tb4_terrain_gate/ros/probe_sim.py --out <dir> --seconds 10
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from tf2_ros import Buffer, TransformListener


def image_to_rgb(msg: Image) -> np.ndarray:
    """Convert a sensor_msgs/Image (rgb8/bgr8) to an RGB uint8 array honouring ``step``."""
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == "bgr8":
        img = img[:, :, ::-1]
    elif msg.encoding != "rgb8":
        raise ValueError(f"Unsupported encoding {msg.encoding}")
    return np.ascontiguousarray(img)


class Probe(Node):
    def __init__(self) -> None:
        super().__init__("terrain_gate_probe", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.stamps: list[tuple[float, float]] = []  # (wall, sim header)
        self.last: Image | None = None
        self.create_subscription(Image, "/oakd/rgb/preview/image_raw", self.on_image, qos_profile_sensor_data)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def on_image(self, msg: Image) -> None:
        self.stamps.append((time.monotonic(), msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9))
        self.last = msg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    rclpy.init()
    node = Probe()
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    result: dict = {"frames": len(node.stamps)}
    if len(node.stamps) > 2:
        wall = node.stamps[-1][0] - node.stamps[0][0]
        sim = node.stamps[-1][1] - node.stamps[0][1]
        result.update(camera_hz_wall=(len(node.stamps) - 1) / wall, camera_hz_sim=(len(node.stamps) - 1) / sim,
                      real_time_factor=sim / wall)
    if node.last is not None:
        msg = node.last
        result.update(encoding=msg.encoding, width=msg.width, height=msg.height, frame_id=msg.header.frame_id)
        rgb = image_to_rgb(msg)
        args.out.mkdir(parents=True, exist_ok=True)
        from PIL import Image as PILImage  # optional; falls back to .npy
        try:
            PILImage.fromarray(rgb).save(args.out / "frame.png")
        except Exception:  # noqa: BLE001
            np.save(args.out / "frame.npy", rgb)
    for target in ("oakd_rgb_camera_optical_frame", "oakd_rgb_camera_frame"):
        try:
            t = node.tf_buffer.lookup_transform("base_link", target, Time(), timeout=Duration(seconds=1.0))
            tr = t.transform.translation
            result[f"tf_base_link_to_{target}"] = [tr.x, tr.y, tr.z]
        except Exception as exc:  # noqa: BLE001
            result[f"tf_base_link_to_{target}"] = f"unavailable: {exc.__class__.__name__}"
    (args.out / "probe.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
