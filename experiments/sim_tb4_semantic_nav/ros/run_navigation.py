"""Stage 3: drive the TurtleBot 4 from A to B with Nav2 once per map and trial.

For every map (ground truth and each available model) Nav2 is restarted, the robot is
teleported to A and a NavigateToPose goal is sent to B. Scoring uses Gazebo's
ground-truth pose against the designed terrain. Finished trials are skipped on rerun.
Run through ``run_navigation.sh``.
"""

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import TransformBroadcaster

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE / "ros"), str(HERE)]
import scenario  # noqa: E402
from capture import teleport  # noqa: E402
from src.simulation.semantic_mapping import label_at  # noqa: E402

FIELDS = ["map", "trial", "status", "nav2_status", "success", "final_distance_m", "path_length_m", "travel_time_s",
          "violation_time_ratio", "violation_distance_m", "violated", "planned_length_m", "planned_violation_ratio"]


def planar(pose) -> tuple[float, float, float]:
    q = pose.orientation
    return pose.position.x, pose.position.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


class NavRunner(Node):
    """Publishes the ground-truth localization transform and records the trajectory."""

    def __init__(self) -> None:
        super().__init__("semantic_nav_runner", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.truth = self.odom = None
        self.truth_wall = time.monotonic()
        self.track: list[tuple[float, float, float, float]] = []
        self.recording = False
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, "/sim_ground_truth_pose", self.on_truth, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.navigate = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.plan = ActionClient(self, ComputePathToPose, "compute_path_to_pose")

    def on_truth(self, msg: Odometry) -> None:
        self.truth, self.truth_wall = planar(msg.pose.pose), time.monotonic()
        if self.recording:
            self.track.append((self.now(), *self.truth))

    def on_odom(self, msg: Odometry) -> None:
        self.odom = msg
        if self.truth is None:
            return
        (tx, ty, tw), (ox, oy, ow) = self.truth, planar(msg.pose.pose)
        yaw = tw - ow
        out = TransformStamped()
        out.header.stamp = (self.get_clock().now() + Duration(seconds=0.1)).to_msg()
        out.header.frame_id, out.child_frame_id = "map", "odom"
        out.transform.translation.x = tx - (math.cos(yaw) * ox - math.sin(yaw) * oy)
        out.transform.translation.y = ty - (math.sin(yaw) * ox + math.cos(yaw) * oy)
        out.transform.rotation.z, out.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.tf.sendTransform(out)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, wall_seconds: float) -> None:
        end = time.monotonic() + wall_seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_future(self, future, sim_timeout: float):
        """Spin until done; None after ``sim_timeout`` simulated (or 8x wall) seconds."""
        start, wall = self.now(), time.monotonic()
        while not future.done():
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.monotonic() - self.truth_wall > 20:
                raise RuntimeError("Gazebo stopped publishing the robot pose (window closed?)")
            if self.now() - start > sim_timeout or time.monotonic() - wall > 8 * sim_timeout:
                return None
        return future.result()


def stamped(node: Node, pose: dict) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id = "map"
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.pose.position.x, msg.pose.position.y = float(pose["x"]), float(pose["y"])
    msg.pose.orientation.z, msg.pose.orientation.w = math.sin(pose["yaw"] / 2), math.cos(pose["yaw"] / 2)
    return msg


def path_stats(x: np.ndarray, y: np.ndarray, layout: dict, base: int, free: int) -> tuple[float, float]:
    """Length of a polyline and the length travelled over non-free terrain."""
    if len(x) < 2:
        return 0.0, 0.0
    step = np.hypot(np.diff(x), np.diff(y))
    bad = label_at((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2, layout["regions"], base) != free
    return float(step.sum()), float(step[bad].sum())


def place_at_start(node: NavRunner, start: dict, gen: Path, step: float) -> None:
    """Drop the robot just above the terrain at A."""
    ground, normal = scenario.ground_pose(np.load(gen / "height.npy"), step, start["x"], start["y"])
    teleport("semantic_nav", "turtlebot4", start["x"], start["y"], ground + 0.02, start["yaw"], normal)


def run_trial(node: NavRunner, cfg: dict, gen: Path, layout: dict, base: int, free: int, traj_path: Path) -> dict:
    nav = cfg["navigation"]
    start, goal = nav["start"], nav["goal"]
    place_at_start(node, start, gen, cfg["relief"]["step"])
    node.spin_for(6.0)
    if math.dist(node.truth[:2], (start["x"], start["y"])) > 0.1:
        raise RuntimeError(f"robot is not at A after teleport: {node.truth}")
    row: dict = {}

    request = ComputePathToPose.Goal(goal=stamped(node, goal), start=stamped(node, start), use_start=True)
    request.planner_id = "GridBased"
    handle = node.wait_future(node.plan.send_goal_async(request), 10)
    result = node.wait_future(handle.get_result_async(), 20) if handle and handle.accepted else None
    poses = result.result.path.poses if result else []
    plan = np.array([[p.pose.position.x, p.pose.position.y] for p in poses]).reshape(-1, 2)
    length, bad = path_stats(plan[:, 0], plan[:, 1], layout, base, free)
    row.update(planned_length_m=length, planned_violation_ratio=bad / length if length else None)

    node.track, node.recording = [], True
    begin = node.now()
    handle = node.wait_future(node.navigate.send_goal_async(NavigateToPose.Goal(pose=stamped(node, goal))), 10)
    status = "rejected"
    if handle and handle.accepted:
        outcome = node.wait_future(handle.get_result_async(), nav["timeout_s_sim"])
        if outcome is None:
            node.wait_future(handle.cancel_goal_async(), 10)
            status = "timeout"
        else:
            status = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted"}.get(
                outcome.status, f"status_{outcome.status}")
    elapsed, node.recording = node.now() - begin, False
    track = np.array(node.track)
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(traj_path, track=track, plan=plan)
    length, bad = path_stats(track[:, 1], track[:, 2], layout, base, free)
    off = label_at(track[:, 1], track[:, 2], layout["regions"], base) != free
    distance = math.dist(track[-1, 1:3], (goal["x"], goal["y"]))
    reached = status == "succeeded" and distance <= nav["goal_tolerance"]
    row.update(nav2_status=status, success=int(reached), final_distance_m=distance, path_length_m=length,
               travel_time_s=elapsed, violation_time_ratio=float(off.mean()), violation_distance_m=bad,
               violated=int(off.any()),
               status="reached" if reached else ("no_plan" if len(plan) == 0 else "failed"))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=scenario.NAMES)
    parser.add_argument("--exp-id", default=None)
    parser.add_argument("--maps", nargs="+", default=None)
    parser.add_argument("--trials", type=int, default=None)
    args = parser.parse_args()
    cfg, gen = scenario.load(args.scenario)
    nav = cfg["navigation"]
    exp_id = args.exp_id or (gen / "latest_exp_id").read_text().strip()
    layout = json.loads((gen / "layout.json").read_text())
    base, free = (layout["class_names"].index(n) for n in (cfg["world"]["base"], cfg["map"]["free_class"]))
    out = ROOT / "results" / "metrics" / "simulation" / exp_id
    scored = json.loads((out / "maps.json").read_text())["models"]
    maps = args.maps or ["ground_truth"] + [m for m, v in scored.items() if v["status"] == "ok"]
    table = out / "navigation_trials.csv"
    done = {(r["map"], int(r["trial"])) for r in csv.DictReader(table.open())} if table.exists() else set()

    rclpy.init()
    for sig in (signal.SIGTERM, signal.SIGHUP):  # closing the terminal must still stop Nav2 (see finally)
        signal.signal(sig, lambda *_: sys.exit(1))
    node = NavRunner()
    deadline = time.monotonic() + 180
    while node.truth is None or node.odom is None:
        rclpy.spin_once(node, timeout_sec=0.2)
        if time.monotonic() > deadline:
            raise TimeoutError("no /sim_ground_truth_pose or /odom from the simulator")
    for name in maps:
        todo = [t for t in range(1, (args.trials or nav["trials"]) + 1) if (name, t) not in done]
        if not todo:
            continue
        # The robot must stand on the map before Nav2 activates its costmaps.
        place_at_start(node, nav["start"], gen, cfg["relief"]["step"])
        node.spin_for(3.0)
        log = (gen / f"nav2_{name}.log").open("w")
        proc = subprocess.Popen(["ros2", "launch", str(HERE / "launch" / "nav2_semantic.launch.py"),
                                 f"map:={gen / 'maps' / (name + '.yaml')}"],
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 120
            while "Managed nodes are active" not in (gen / f"nav2_{name}.log").read_text():
                node.spin_for(1.0)
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Nav2 did not become active, see nav2_{name}.log")
            node.spin_for(5.0)
            for trial in todo:
                row = {"map": name, "trial": trial,
                       **run_trial(node, cfg, gen, layout, base, free, gen / "tracks" / exp_id / f"{name}_{trial}.npz")}
                new = not table.exists()
                with table.open("a", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
                print(json.dumps(row, default=float), flush=True)
        finally:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            node.spin_for(3.0)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
