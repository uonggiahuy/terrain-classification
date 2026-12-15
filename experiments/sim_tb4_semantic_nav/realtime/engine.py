"""Realtime terrain navigation: live camera -> classifier -> growing semantic map -> Nav2.

The robot knows the goal coordinates and its own pose (Gazebo ground truth). What is drivable
comes only from the chosen model, frame by frame. The designed terrain is used for scoring and
for the optional GUI comparison, never for the map the robot drives on.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid, Path as PathMsg
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
GATE = EXP.parent / "sim_tb4_terrain_gate"
sys.path[:0] = [str(ROOT), str(EXP / "ros"), str(EXP)]
import scenario  # noqa: E402
from run_navigation import NavRunner, path_stats, place_at_start, planar, stamped  # noqa: E402
from src.simulation import semantic_mapping as sm  # noqa: E402
from src.simulation.online_mapping import OnlineSemanticMap, PoseBuffer, find_route, known_part  # noqa: E402

CAMERA_FORWARD_M = -0.06  # base_link -> OAK-D, measured in sim_tb4_terrain_gate/DESIGN.md
CAMERA_TOPIC = "/oakd/rgb/preview/image_raw"
FRAME_PERIOD_S = 0.1      # at most 10 frames per simulated second, plenty at 0.26 m/s
MAX_ATTEMPTS = 5          # failed tries per run; the robot backs out and looks around after each one
STALL_S = 12.0            # simulated seconds without moving before the robot backs out
OUT = EXP / "generated" / "realtime"


class SimCrash(RuntimeError):
    """Gazebo died or never became ready."""


class Stopped(Exception):
    """The user pressed stop."""


@dataclass
class Options:
    scenario: str = "road"
    model: str = "cnn"
    max_speed: float = 0.26
    goal: tuple[float, float] | None = None  # None = B of the scenario


@dataclass
class State:
    """Everything the GUI draws; replaced field by field by the engine threads."""

    scenario: str | None = None
    model: str | None = None
    max_speed: float | None = None
    goal: tuple[float, float] | None = None
    phase: str = "idle"      # idle, starting, looking, driving, done, error
    message: str = "Chọn kịch bản và mô hình, rồi bấm Bắt đầu."
    view: tuple | None = None  # (frame number, RGB image, patch labels or None), always from one frame
    labels: np.ndarray | None = None
    pose: tuple[float, float, float] | None = None
    track: list = field(default_factory=list)
    plan: np.ndarray | None = None
    latency_ms: float | None = None
    fps: float | None = None
    frames: int = 0
    fallback: int = 0
    patches: int = 0
    elapsed: float = 0.0
    distance: float | None = None
    path_length: float = 0.0
    forbidden_m: float = 0.0
    result: dict | None = None


def demo_world(gen: Path) -> Path:
    """Copy of the navigation world without the A/B markers.

    The robot camera has no visibility mask, so the coloured goal disc on the ground would be
    classified as terrain. The GUI draws the flags instead.
    """
    source = gen / "semantic_nav.sdf"
    if not source.is_file():
        raise RuntimeError("Chưa tạo world; hãy chạy make_world.py trước")
    text = re.sub(r'    <model name="marker_[^"]*">.*?</model>\n', "", source.read_text(), flags=re.S)
    if "marker_" in text:
        raise RuntimeError("Không bỏ được cờ A/B khỏi world")
    target = OUT / gen.name / "semantic_nav.sdf"  # the file stem must stay the world name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


class DemoNode(NavRunner):
    """Adds the camera, the live ``/map`` publisher and a stoppable wait to ``NavRunner``."""

    def __init__(self, stop: threading.Event) -> None:
        super().__init__()
        self.stop = stop
        self.poses = PoseBuffer()
        self.frame: tuple[float, np.ndarray] | None = None
        self.plan_xy: np.ndarray | None = None
        self.on_tick = None
        self.drive = self.create_publisher(Twist, "/diffdrive_controller/cmd_vel_unstamped", 10)
        self.spin_action = ActionClient(self, Spin, "spin")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", latched)
        self.create_subscription(Image, CAMERA_TOPIC, self.on_image, qos_profile_sensor_data)
        self.create_subscription(PathMsg, "/plan", self.on_plan, 1)

    def on_truth(self, msg) -> None:
        super().on_truth(msg)
        stamp = msg.header.stamp
        self.poses.add(stamp.sec + stamp.nanosec * 1e-9, *planar(msg.pose.pose))

    def on_image(self, msg: Image) -> None:
        rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        self.frame = (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, rgb.reshape(msg.height, msg.width, 3))

    def on_plan(self, msg: PathMsg) -> None:
        self.plan_xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses]).reshape(-1, 2)

    def publish_map(self, occupancy: np.ndarray, resolution: float) -> None:
        msg = OccupancyGrid()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = resolution
        msg.info.height, msg.info.width = occupancy.shape
        msg.info.origin.orientation.w = 1.0
        msg.data = occupancy.astype(np.int8).ravel().tolist()
        self.map_pub.publish(msg)

    def step(self) -> None:
        rclpy.spin_once(self, timeout_sec=0.05)
        if self.on_tick:
            self.on_tick()
        if self.stop.is_set():
            raise Stopped

    def spin_for(self, wall_seconds: float) -> None:
        end = time.monotonic() + wall_seconds
        while time.monotonic() < end:
            self.step()

    def wait_future(self, future, sim_timeout: float):
        start, wall = self.now(), time.monotonic()
        while not future.done():
            self.step()
            if time.monotonic() - self.truth_wall > 20:
                raise RuntimeError("Gazebo ngừng gửi vị trí robot (cửa sổ đã bị đóng?)")
            if self.now() - start > sim_timeout or time.monotonic() - wall > 8 * sim_timeout:
                return None
        return future.result()

    def back_out(self) -> float:
        """Reverse for a few seconds to leave a spot where the robot hangs; returns metres moved."""
        start, begin = self.truth, self.now()
        msg = Twist()
        msg.linear.x = -0.2
        while self.now() - begin < 4.0:
            self.drive.publish(msg)
            self.step()
        self.drive.publish(Twist())
        return math.dist(start[:2], self.truth[:2])

    def stalled(self) -> bool:
        """True when the robot has not moved during the last ``STALL_S`` simulated seconds."""
        if not self.track or self.now() - self.track[0][0] < STALL_S:
            return False
        recent = [p for p in self.track[-4000:] if p[0] >= self.now() - STALL_S]
        return all(math.dist(p[1:3], self.truth[:2]) < 0.05 for p in recent)

    def run_action(self, client: ActionClient, goal, sim_timeout: float) -> str:
        """Send a goal and wait; the goal is cancelled on timeout and on stop."""
        if not client.wait_for_server(timeout_sec=10):
            return "no_server"
        handle = self.wait_future(client.send_goal_async(goal), 10)
        if not handle or not handle.accepted:
            return "rejected"
        try:
            outcome = self.wait_future(handle.get_result_async(), sim_timeout)
        except Stopped:
            handle.cancel_goal_async()
            for _ in range(20):
                rclpy.spin_once(self, timeout_sec=0.05)
            raise
        if outcome is None:
            self.wait_future(handle.cancel_goal_async(), 10)
            return "timeout"
        return "succeeded" if outcome.status == GoalStatus.STATUS_SUCCEEDED else "aborted"


class Vision:
    """Owns the classifier process and the thread that feeds it the newest camera frame."""

    def __init__(self, model: str) -> None:
        python = os.environ.get("TERRAIN_ML_PYTHON")
        if not python:
            raise RuntimeError("Chưa đặt TERRAIN_ML_PYTHON; hãy chạy demo bằng run_demo.sh")
        self.model, self.link = model, None
        self.folder = tempfile.TemporaryDirectory(prefix="terrain_demo_")
        address, key = f"{self.folder.name}/link", secrets.token_hex(16)
        self.listener = Listener(address, authkey=key.encode())
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH")}
        self.log = (OUT / "worker.log").open("w")
        self.proc = subprocess.Popen([python, str(HERE / "worker.py"), address, model], stdout=self.log,
                                     stderr=subprocess.STDOUT, env={**env, "DEMO_AUTHKEY": key}, start_new_session=True)
        self.listener._listener._socket.settimeout(90)
        self.link = self.listener.accept()
        hello = self.link.recv()
        if "error" in hello:
            raise RuntimeError(f"Không nạp được mô hình {model}: {hello['error']}")
        self.classes, self.device = hello["classes"], hello["device"]
        self.running = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self, node: DemoNode, online: OnlineSemanticMap, lock: threading.Lock, state: State) -> None:
        self.running.set()
        self.thread = threading.Thread(target=self._loop, args=(node, online, lock, state), daemon=True)
        self.thread.start()

    def _loop(self, node: DemoNode, online: OnlineSemanticMap, lock: threading.Lock, state: State) -> None:
        last, times = 0.0, []
        while self.running.is_set():
            frame = node.frame
            if frame is None or frame[0] - last < FRAME_PERIOD_S:
                time.sleep(0.004)
                continue
            stamp, image = frame
            pose = node.poses.at(stamp)
            if pose is None:
                time.sleep(0.004)
                continue
            last = stamp
            try:
                self.link.send_bytes(online.patches(image).tobytes())
                answer = self.link.recv()
            except (EOFError, OSError):
                if self.running.is_set():
                    state.message = "Tiến trình mô hình đã dừng; xem worker.log"
                    node.stop.set()
                return
            labels = np.array(answer["labels"])
            with lock:
                online.add_frame(labels, pose)
            now = time.monotonic()
            times = [t for t in times if now - t < 2.0] + [now]
            state.latency_ms = answer["ms"]
            state.fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None
            state.frames += 1
            state.view = (state.frames, image, labels)
            state.patches += len(labels)
            state.fallback += answer["fallback"]

    def pause(self) -> None:
        self.running.clear()
        if self.thread:
            self.thread.join(5)
            self.thread = None

    def close(self) -> None:
        self.pause()
        if self.link:
            self.link.close()
        self.listener.close()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()
        self.folder.cleanup()


class Engine:
    """Runs one demo at a time in a background thread; the simulator is kept between runs."""

    def __init__(self) -> None:
        self.state = State()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.vision: Vision | None = None
        self.node: DemoNode | None = None
        self.sim: subprocess.Popen | None = None
        self.bridge: subprocess.Popen | None = None  # robot camera -> ROS
        self.sim_key: tuple | None = None
        OUT.mkdir(parents=True, exist_ok=True)

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, options: Options) -> None:
        if self.busy:
            return
        self.stop_event.clear()
        self.state = State(**asdict(options), phase="starting", message="Đang chuẩn bị...")
        self.thread = threading.Thread(target=self._guarded, args=(options, self.state), daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def shutdown(self) -> None:
        self.stop()
        if self.thread:
            self.thread.join(40)
        if self.vision:
            self.vision.close()
            self.vision = None
        self._stop_sim()
        if rclpy.ok():
            rclpy.shutdown()

    # ------------------------------------------------------------------ processes

    def _stop_sim(self) -> None:
        if self.bridge:
            self.bridge.kill()
            self.bridge.wait()
            self.bridge = None
        if self.sim is None:
            return
        for name in ("INT", "TERM", "KILL"):  # only processes of the simulator's own session
            subprocess.run(["pkill", f"-{name}", "-s", str(self.sim.pid)])
            for _ in range(20):
                if subprocess.run(["pgrep", "-s", str(self.sim.pid)], capture_output=True).returncode:
                    break
                time.sleep(0.2)
        self.sim.poll()
        self.sim = self.sim_key = None
        if self.node:
            self.node.destroy_node()
            self.node = None

    def _start_sim(self, opt: Options, cfg: dict, gen: Path, state: State) -> None:
        """Start Gazebo if needed, on the NVIDIA card when there is one.

        The browser draws the 3D page on the integrated GPU; sharing that one slows the simulation several
        times. Gazebo sometimes crashes while starting on the NVIDIA card, hence the retries and the fallback.
        """
        tries = [True] * 4 + [False] if shutil.which("nvidia-smi") else [False] * 2
        for i, nvidia in enumerate(tries):
            try:
                return self._launch_sim(opt, cfg, gen, state, nvidia)
            except SimCrash:
                if i == len(tries) - 1:
                    raise

    def _launch_sim(self, opt: Options, cfg: dict, gen: Path, state: State, nvidia: bool) -> None:
        key = (opt.scenario,)
        if self.sim_key == key and self.sim and self.sim.poll() is None:
            return
        self._stop_sim()
        state.message = "Đang mở Gazebo và TurtleBot 4 (khoảng 1 phút)..."
        spawn = cfg["navigation"]["spawn"]
        world = demo_world(gen)
        env = dict(os.environ)
        if nvidia:
            env.update(__NV_PRIME_RENDER_OFFLOAD="1", __GLX_VENDOR_LIBRARY_NAME="nvidia")
        with (OUT / "sim.log").open("w") as log:
            self.sim = subprocess.Popen(
                ["ros2", "launch", str(GATE / "launch" / "terrain_gate_sim.launch.py"),
                 f"world_file:={world}", "gui:=false",
                 *(f"{k}:={spawn[k]}" for k in ("x", "y", "yaw"))],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        self.sim_key = key
        prepare = subprocess.Popen(["/usr/bin/python3", str(EXP / "ros" / "prepare_world.py"), opt.scenario],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.node = DemoNode(self.stop_event)
        deadline, checked = time.monotonic() + 90, 0.0
        try:
            while self.node.odom is None or self.node.truth is None or self.node.frame is None or prepare.poll() is None:
                self.node.step()
                if time.monotonic() - checked > 1:
                    checked = time.monotonic()
                    if re.search(r"ign gazebo-\d+\]: process has died", (OUT / "sim.log").read_text(errors="replace")):
                        raise SimCrash("Gazebo không khởi động được; xem generated/realtime/sim.log")
                if time.monotonic() > deadline or self.sim.poll() is not None:
                    raise SimCrash("Gazebo không khởi động được; xem generated/realtime/sim.log")
            # Create 3 motion_control streams zero velocities to the drive topic and stalls Nav2.
            while subprocess.run(["pkill", "-s", str(self.sim.pid), "-x", "motion_control"]).returncode:
                self.node.spin_for(1.0)
                if time.monotonic() > deadline:
                    raise RuntimeError("Không thấy motion_control; xem generated/realtime/sim.log")
            self._drop_unused_sensors()
            self.node.frame = None
            while self.node.frame is None:
                self.node.step()
                if time.monotonic() > deadline:
                    raise RuntimeError("Không nhận được ảnh camera; xem generated/realtime/sim.log")
            self.node.spin_for(3.0)
        except BaseException:
            prepare.kill()
            self.sim_key = None  # half-started: rebuild on the next run
            raise

    def _drop_unused_sensors(self) -> None:
        """Let Gazebo skip sensors nobody reads: cliff, IR, lidar, depth and point cloud.

        It renders them only while a bridge is subscribed, and they cost about half the simulation
        speed. The camera gets a colour-only bridge instead.
        """
        unused = "__node:=(cliff_|ir_intensity_|lidar_bridge|bumper_contact|.*camera_bridge)"
        subprocess.run(["pkill", "-s", str(self.sim.pid), "-f", unused])
        topic = "/world/semantic_nav/model/turtlebot4/link/oakd_rgb_camera_frame/sensor/rgbd_camera/image"
        with (OUT / "sim.log").open("a") as log:
            self.bridge = subprocess.Popen(
                ["/opt/ros/humble/lib/ros_gz_bridge/parameter_bridge",
                 f"{topic}@sensor_msgs/msg/Image[ignition.msgs.Image",
                 "--ros-args", "-r", "__node:=demo_rgb_bridge", "-r", f"{topic}:={CAMERA_TOPIC}"],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)

    @staticmethod
    def _stop_nav2(stack: subprocess.Popen) -> None:
        for sig in (signal.SIGINT, signal.SIGKILL):
            try:
                os.killpg(stack.pid, sig)
                stack.wait(15)
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue

    # ------------------------------------------------------------------ one run

    def _guarded(self, opt: Options, state: State) -> None:
        try:
            self._run(opt, state)
        except Stopped:
            state.phase, state.message = "done", state.message if "đã dừng;" in state.message else "Đã dừng theo yêu cầu."
        except Exception as error:
            state.phase, state.message = "error", str(error) or type(error).__name__
        finally:
            if self.vision:
                self.vision.pause()
            if self.node:
                self.node.on_tick = None

    def _drive(self, node: DemoNode, state: State, current_map, grid: sm.GridSpec, goal: dict, deadline: float) -> tuple[str, int]:
        """Lead the robot to the goal over ground it has already seen.

        Every half second the best route to the goal is searched on the live map, unknown cells
        included. Nav2 is sent only to the last known cell of that route, facing the unknown part, so
        the camera sees what comes next. The target moves on before the robot gets there.
        """
        def cell(x: float, y: float) -> tuple[int, int]:
            row, col, _ = grid.cells(np.array([x]), np.array([y]))
            return int(np.clip(row[0], 0, grid.rows - 1)), int(np.clip(col[0], 0, grid.cols - 1))

        def look_around(text: str) -> None:
            state.phase, state.message = "looking", text
            node.run_action(node.spin_action, Spin.Goal(target_yaw=2 * math.pi, time_allowance=DurationMsg(sec=30)), 35)

        def cancel(handle) -> None:
            if handle and handle.status in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING):
                node.wait_future(handle.cancel_goal_async(), 10)

        if not node.navigate.wait_for_server(timeout_sec=10):
            raise RuntimeError("Nav2 không nhận đích")
        cx, cy = grid.centers()
        failures, handle, result, sent, sent_at = 0, None, None, None, 0.0
        look_around("Robot quay một vòng để quan sát.")
        try:
            while node.now() < deadline:
                occupancy, here = current_map(), node.truth
                route = find_route(occupancy, cell(*here[:2]), cell(goal["x"], goal["y"]))
                if route is None:
                    cancel(handle)
                    handle = sent = None
                    failures += 1
                    if failures >= MAX_ATTEMPTS:
                        return "no_route", failures
                    look_around(f"Chưa thấy đường tới đích, quan sát lại (lần {failures}).")
                    continue
                state.phase, state.message = "driving", "Robot đang đi tới đích."
                last = known_part(occupancy, route)
                final = last == len(route) - 1
                ahead = route[min(last + 3, len(route) - 1)]
                x, y = (goal["x"], goal["y"]) if final else (float(cx[route[last]]), float(cy[route[last]]))
                yaw = goal["yaw"] if final else math.atan2(cy[ahead] - y, cx[ahead] - x)
                done = result is not None and result.done()
                if done and sent and sent[3] and result.result().status == GoalStatus.STATUS_SUCCEEDED:
                    return "succeeded", failures + 1
                failed = done and result.result().status == GoalStatus.STATUS_ABORTED
                stalled = handle is not None and node.now() - sent_at > STALL_S and node.stalled()
                if failed or stalled:
                    cancel(handle)
                    handle = result = sent = None
                    failures += 1
                    if failures >= MAX_ATTEMPTS:
                        return "stalled" if stalled else "aborted", failures
                    state.message = "Robot không đi tiếp được, đang lùi lại."
                    node.back_out()
                    look_around(f"Robot quan sát lại (lần {failures}).")
                    continue
                turn = 0.0 if sent is None else abs(math.remainder(yaw - sent[2], 2 * math.pi))
                moved = sent is None or math.dist(sent[:2], (x, y)) > 0.3 or turn > 0.6 or final != sent[3]
                if moved or done:
                    handle = node.wait_future(node.navigate.send_goal_async(
                        NavigateToPose.Goal(pose=stamped(node, {"x": x, "y": y, "yaw": yaw}))), 10)
                    if handle is None or not handle.accepted:
                        return "rejected", failures + 1
                    result, sent = handle.get_result_async(), (x, y, yaw, final)
                    sent_at = node.now() if moved else sent_at
                node.spin_for(0.5)
            cancel(handle)
            return "timeout", failures + 1
        except Stopped:
            if handle:
                handle.cancel_goal_async()
                for _ in range(20):
                    rclpy.spin_once(node, timeout_sec=0.05)
            raise

    def _run(self, opt: Options, state: State) -> None:
        cfg, gen = scenario.load(opt.scenario)
        layout = json.loads((gen / "layout.json").read_text())
        names, nav = layout["class_names"], cfg["navigation"]
        base, free = names.index(cfg["world"]["base"]), names.index(cfg["map"]["free_class"])
        res = cfg["map"]["resolution"]
        cells = round(cfg["world"]["size"] / res)
        grid = sm.GridSpec(0.0, 0.0, res, cells, cells)
        goal = {**nav["goal"], **({"x": opt.goal[0], "y": opt.goal[1]} if opt.goal else {})}

        if self.vision and (self.vision.model != opt.model or self.vision.proc.poll() is not None):
            self.vision.close()
            self.vision = None
        if self.vision is None:
            state.message = "Đang nạp mô hình..."
            self.vision = Vision(opt.model)
            if self.vision.classes != names:
                raise RuntimeError("Thứ tự lớp của mô hình khác với kịch bản")
        if not rclpy.ok():
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # server.py handles signals
        self._start_sim(opt, cfg, gen, state)
        node = self.node

        online = OnlineSemanticMap(sm.CameraModel(**cfg["camera"]), grid, len(names), cfg["patches"]["top_rows"],
                                   cfg["patches"]["stride"], CAMERA_FORWARD_M)
        lock = threading.Lock()
        tick = {"map": 0.0, "view": 0.0, "begin": None}
        node.track, node.recording, node.plan_xy = [], False, None

        def on_tick() -> None:
            now = time.monotonic()
            if now - tick["map"] > 0.4:
                tick["map"] = now
                online.mark_visited(*node.truth[:2], 0.3)
                with lock:
                    labels, occupancy = online.labels(), online.occupancy(free)
                state.labels = labels
                node.publish_map(occupancy, res)
            if now - tick["view"] > 0.1 and node.truth:
                tick["view"] = now
                state.pose, state.plan = node.truth, node.plan_xy
                state.distance = math.dist(node.truth[:2], (goal["x"], goal["y"]))
                if tick["begin"] is not None and len(node.track) > 1:
                    track = np.array(node.track)[:, 1:3]
                    state.track = track[::10]
                    state.elapsed = node.now() - tick["begin"]
                    state.path_length, state.forbidden_m = path_stats(*track.T, layout, base, free)

        state.message = "Đang đặt robot tại A và mở Nav2..."
        place_at_start(node, nav["start"], gen, cfg["relief"]["step"])
        node.on_tick = on_tick
        online.mark_visited(nav["start"]["x"], nav["start"]["y"], 0.65)
        node.spin_for(3.0)
        if math.dist(node.truth[:2], (nav["start"]["x"], nav["start"]["y"])) > 0.15:
            raise RuntimeError("Robot không đứng tại A sau khi đặt lại")
        log_path = OUT / "nav2.log"
        stack = None
        status, attempts = "failed", 0
        try:
            for attempt in (1, 2, 3):  # on a busy computer a Nav2 node sometimes misses its start-up call
                with log_path.open("w") as log:
                    stack = subprocess.Popen(["ros2", "launch", str(HERE / "nav2_realtime.launch.py"),
                                              f"max_speed:={opt.max_speed}"], stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                deadline = time.monotonic() + 40
                while not (active := "Managed nodes are active" in log_path.read_text()) \
                        and stack.poll() is None and time.monotonic() < deadline:
                    node.spin_for(0.5)
                if active:
                    break
                self._stop_nav2(stack)
                state.message = f"Nav2 chưa khởi động được, đang thử lại (lần {attempt + 1}/3)..."
            else:
                raise RuntimeError("Nav2 không khởi động được; xem generated/realtime/nav2.log")
            node.spin_for(2.0)
            self.vision.start(node, online, lock, state)
            node.track, node.recording = [], True
            begin = tick["begin"] = node.now()

            def current_map() -> np.ndarray:
                with lock:
                    return online.occupancy(free)

            status, attempts = self._drive(node, state, current_map, grid, goal, begin + nav["timeout_s_sim"])
            on_tick()
            node.recording = False
        finally:
            node.recording = False
            if stack:
                self._stop_nav2(stack)

        track = np.array(node.track)
        length, forbidden = path_stats(track[:, 1], track[:, 2], layout, base, free)
        distance = math.dist(track[-1, 1:3], (goal["x"], goal["y"]))
        reached = status == "succeeded" and distance <= nav["goal_tolerance"]
        with lock:
            truth = sm.label_at(*grid.centers(), layout["regions"], base)
            metrics = sm.map_metrics(truth, online.labels(), names, free) if state.frames else None
        state.result = {"reached": reached, "nav2_status": status, "attempts": attempts, "final_distance_m": distance,
                        "path_length_m": length, "forbidden_m": forbidden, "time_s": node.now() - begin,
                        "frames": state.frames, "patches": state.patches, "fallback_patches": state.fallback,
                        "map": {k: metrics[k] for k in ("coverage", "map_accuracy", "fp_rate", "fn_rate")}
                        if metrics else None}
        state.path_length, state.forbidden_m, state.distance = length, forbidden, distance
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{opt.scenario}_{opt.model}"
        (OUT / f"{name}.json").write_text(json.dumps({"options": asdict(opt), "goal": goal, **state.result}, indent=2))
        np.savez_compressed(OUT / f"{name}.npz", track=track, labels=online.labels())
        state.message = ("Robot đã tới đích." if reached else
                         "Hết thời gian, robot chưa tới đích." if status == "timeout" else
                         "Robot không tìm được đường tới đích.")
        state.phase = "done"
