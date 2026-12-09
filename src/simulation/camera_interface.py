"""TODO / Not Implemented: Robot RGB camera acquisition interface for NVIDIA Isaac Sim.

Do not import omni/isaacsim packages until the target Isaac Sim version and Python
environment compatibility are verified on the simulation workstation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CameraFrame:
    """Normalized RGB camera frame contract passed from simulation to inference."""

    rgb: Any
    timestamp_sec: float
    frame_id: int
    camera_id: str = "robot_front_camera"


class BaseCameraInterface(ABC):
    """Abstract RGB camera stream interface decoupled from simulator internals."""

    @abstractmethod
    def connect(self) -> None:
        """Attach to the camera sensor after simulator initialization."""

    @abstractmethod
    def read_rgb_frame(self) -> CameraFrame:
        """Read one RGB uint8 frame (H, W, 3) from the active camera."""

    @abstractmethod
    def close(self) -> None:
        """Release camera resources cleanly."""


class IsaacSimCameraAdapter(BaseCameraInterface):
    """TODO: Isaac Sim camera adapter; implement only after verifying Isaac Sim API."""

    def __init__(self, prim_path: str | None = None, resolution: tuple[int, int] | None = None) -> None:
        """Store unverified camera prim configuration from configs/simulation.yaml."""
        self.prim_path = prim_path
        self.resolution = resolution

    def connect(self) -> None:
        """TODO: Connect to verified Isaac Sim camera sensor / replicator annotator."""
        raise NotImplementedError(
            "TODO: verify Isaac Sim version and camera prim_path before implementing connect()."
        )

    def read_rgb_frame(self) -> CameraFrame:
        """TODO: Acquire RGB frame and convert to uint8 (H, W, 3) RGB order."""
        raise NotImplementedError(
            "TODO: verify Isaac Sim camera frame acquisition API before implementing read_rgb_frame()."
        )

    def close(self) -> None:
        """TODO: Cleanly detach simulation camera annotator."""
        raise NotImplementedError(
            "TODO: implement Isaac Sim camera cleanup after API verification."
        )
