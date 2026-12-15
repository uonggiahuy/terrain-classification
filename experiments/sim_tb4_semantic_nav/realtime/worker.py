"""Classifier process of the realtime demo, run in the ML environment (ROS uses the system Python).

Receives raw RGB patches over a local socket and answers with class indices and confidences.
Started by ``engine.py``: ``worker.py <socket> <model>``; the key comes from ``DEMO_AUTHKEY``.
"""

import os
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np  # noqa: E402

from src.inference import TerrainClassifier  # noqa: E402


def main() -> None:
    address, model = sys.argv[1:3]
    with Client(address, authkey=os.environ["DEMO_AUTHKEY"].encode()) as link:
        try:
            classifier = TerrainClassifier(model, device="auto")
            for _ in range(2):  # warm up before the first real frame
                classifier.predict_batch(np.zeros((18, 64, 64, 3), np.uint8))
        except Exception as error:  # reported to the GUI instead of dying silently
            link.send({"error": f"{type(error).__name__}: {error}"})
            return
        link.send({"ready": True, "device": str(classifier.device), "classes": list(classifier.CLASS_NAMES)})
        while True:
            try:
                data = link.recv_bytes()
            except EOFError:
                return
            patches = np.frombuffer(data, np.uint8).reshape(-1, 64, 64, 3)
            start = time.perf_counter()
            results = classifier.predict_batch(patches)
            link.send({"labels": [int(r["class_id"]) for r in results],
                       "confidence": [float(r["confidence"]) for r in results],
                       "fallback": sum(r["early_exit"] is False for r in results),
                       "ms": 1000 * (time.perf_counter() - start)})


if __name__ == "__main__":
    main()
