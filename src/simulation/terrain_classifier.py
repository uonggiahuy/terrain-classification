"""TODO / Not Implemented: Bridge simulated robot camera frames to patch/realtime inference."""

from __future__ import annotations

from typing import Any

from src.inference.patch_predictor import BasePatchPredictor
from src.inference.realtime_predictor import FramePredictionSummary, RealtimeConfig
from src.simulation.camera_interface import CameraFrame


class SimulationTerrainClassifier:
    """TODO: Run 64x64 terrain patch classification on simulated robot RGB frames."""

    def __init__(
        self,
        predictor: BasePatchPredictor | None = None,
        realtime_config: RealtimeConfig | None = None,
    ) -> None:
        """Store predictor and realtime inference configuration."""
        self.predictor = predictor
        self.realtime_config = realtime_config or RealtimeConfig()

    def classify_frame(self, frame: CameraFrame) -> FramePredictionSummary:
        """TODO: Extract patches from CameraFrame.rgb and return patch predictions + FPS."""
        raise NotImplementedError(
            "TODO: implement SimulationTerrainClassifier.classify_frame() after inference pipeline is ready."
        )

    def render_overlay(self, frame: CameraFrame, summary: FramePredictionSummary) -> Any:
        """TODO: Render patch-level terrain predictions and confidence onto camera frame."""
        raise NotImplementedError(
            "TODO: implement simulation overlay rendering after realtime predictor is ready."
        )
