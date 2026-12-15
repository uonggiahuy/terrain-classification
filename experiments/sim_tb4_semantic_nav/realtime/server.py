"""Local web server of the realtime demo: static page, scene data and a small JSON API.

Listens on 127.0.0.1 only. Start it with ``run_demo.sh``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import signal
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from ament_index_python.packages import get_package_share_directory
from PIL import Image

from engine import EXP, Engine, Options, scenario

WEB = Path(__file__).resolve().parent / "web"
MODELS = ["adaptive_ensemble", "cnn", "random_forest", "svm", "knn"]
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
         ".dae": "model/vnd.collada+xml"}
MESHES = {"body_visual.dae": "irobot_create_description", "bumper_visual.dae": "irobot_create_description",
          **{f"{n}.dae": "turtlebot4_description" for n in
             ("shell", "tower_sensor_plate", "tower_standoff", "rplidar", "camera_bracket", "weight_block")}}


def scene(name: str) -> dict:
    """Terrain design and relief, for drawing only."""
    cfg, gen = scenario.load(name)
    layout = json.loads((gen / "layout.json").read_text())
    names = layout["class_names"]
    return {"name": name, "size": cfg["world"]["size"], "classes": names, "regions": layout["regions"],
            "base": names.index(cfg["world"]["base"]), "free": names.index(cfg["map"]["free_class"]),
            "start": cfg["navigation"]["start"], "goal": cfg["navigation"]["goal"], "dim": cfg["world"]["light"] == "L1",
            "goal_tolerance": cfg["navigation"]["goal_tolerance"], "texture_period": cfg["world"]["texture_period"],
            "step": cfg["relief"]["step"], "top_rows": cfg["patches"]["top_rows"], "stride": cfg["patches"]["stride"],
            "height": np.load(gen / "height.npy").round(4).tolist()}


def snapshot(engine: Engine, seen: float) -> dict:
    """Current state; the camera frame is included only when the page has not shown it yet."""
    s = engine.state
    out = {"busy": engine.busy, "scenario": s.scenario, "model": s.model,
           "max_speed": s.max_speed, "goal": s.goal, "phase": s.phase, "message": s.message, "pose": s.pose, "latency_ms": s.latency_ms,
           "fps": s.fps, "frames": s.frames, "fallback": s.fallback, "patches": s.patches, "elapsed": s.elapsed,
           "distance": s.distance, "path_length": s.path_length, "forbidden_m": s.forbidden_m, "result": s.result,
           "track": np.asarray(s.track).round(3).tolist(),
           "plan": None if s.plan is None else s.plan[::3].round(3).tolist(),
           "labels": None if s.labels is None else s.labels.ravel().tolist()}
    view = s.view
    if view and view[0] != seen:
        buffer = io.BytesIO()
        Image.fromarray(view[1]).save(buffer, "JPEG", quality=85)
        out["view"] = {"id": view[0], "jpeg": base64.b64encode(buffer.getvalue()).decode(),
                       "labels": None if view[2] is None else view[2].tolist()}
    return out


def parse_options(data: dict) -> Options:
    """Validate a start request; raises ValueError on anything unexpected."""
    if data.get("scenario") not in scenario.NAMES or data.get("model") not in MODELS:
        raise ValueError("Kịch bản hoặc mô hình không hợp lệ")
    speed, goal = float(data.get("max_speed", 0.26)), data.get("goal")
    if not 0.05 <= speed <= 0.26:
        raise ValueError("Tốc độ phải từ 0,05 đến 0,26 m/s")
    if goal is not None:
        goal = (float(goal[0]), float(goal[1]))
        if not all(0.4 <= v <= 9.6 for v in goal):
            raise ValueError("Đích phải nằm trong khu vực")
    return Options(data["scenario"], data["model"], speed, goal)


class Handler(BaseHTTPRequestHandler):
    engine: Engine

    def log_message(self, *_args) -> None:
        pass

    def reply(self, body: bytes | dict, kind: str = "application/json", code: int = 200, cache: bool = False) -> None:
        if isinstance(body, dict):
            body = json.dumps(body, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self) -> bool:
        """Refuse other host names, so a web page elsewhere cannot reach the demo through DNS tricks."""
        if self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost"):
            return True
        self.reply({"error": "forbidden"}, code=403)
        return False

    def do_GET(self) -> None:
        if not self.local():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path == "/api/state":
                return self.reply(snapshot(self.engine, float(query.get("seen", ["-1"])[0])))
            if url.path == "/api/scene":
                name = query.get("scenario", [""])[0]
                return self.reply(scene(name)) if name in scenario.NAMES else self.reply({"error": "scenario"}, code=404)
            parts = url.path.strip("/").split("/")
            if parts[0] == "mesh" and len(parts) == 2 and parts[1] in MESHES:
                path = Path(get_package_share_directory(MESHES[parts[1]])) / "meshes" / parts[1]
            elif parts[0] == "texture" and len(parts) == 2:
                path = (EXP / "generated" / "textures" / parts[1]).resolve()
                if path.parent != EXP / "generated" / "textures":
                    raise FileNotFoundError
            else:
                path = (WEB / (url.path.lstrip("/") or "index.html")).resolve()
                if WEB not in path.parents:
                    raise FileNotFoundError
            self.reply(path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"),
                       cache=parts[0] in ("mesh", "texture", "vendor"))
        except (FileNotFoundError, IsADirectoryError):
            self.reply({"error": "not found"}, code=404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        # The custom header cannot be sent cross-site without a CORS preflight, which is never granted.
        if not self.local():
            return
        if self.headers.get("X-Demo") != "1":
            return self.reply({"error": "forbidden"}, code=403)
        try:
            data = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4096)) or b"{}")
            if self.path == "/api/start":
                if self.engine.busy:
                    return self.reply({"error": "Robot đang chạy"}, code=409)
                self.engine.start(parse_options(data))
            elif self.path == "/api/stop":
                self.engine.stop()
            else:
                return self.reply({"error": "not found"}, code=404)
            self.reply({"ok": True})
        except (ValueError, TypeError, IndexError) as error:
            self.reply({"error": str(error)}, code=400)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    Handler.engine = Engine()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, lambda *_: threading.Thread(target=server.shutdown).start())
    address = f"http://127.0.0.1:{args.port}"
    print(f"Demo: {address}  (Ctrl+C để thoát)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    finally:
        print("Đang tắt Gazebo và mô hình...", flush=True)
        Handler.engine.shutdown()


if __name__ == "__main__":
    sys.exit(main())
