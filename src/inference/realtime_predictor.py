"""TODO / Not Implemented: Realtime camera/video terrain patch inference pipeline.

Pipeline: Camera/Video Frame -> ROI/Patch Extraction (64x64) -> Batch Prediction -> Visualization.
Note: Patch-level terrain classification is NOT pixel-level semantic segmentation.

Scaffold only: no camera capture, OpenCV windowing, model loading, or training on import.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.inference.patch_predictor import BasePatchPredictor, PredictionResult


@dataclass(frozen=True)
class RealtimeConfig:
    """Configuration contract for frame-to-patch realtime inference and benchmarking."""

    patch_size: int = 64
    patch_stride: int = 64
    batch_size: int = 64
    device: str = "auto"
    confidence_threshold: float | None = None
    roi_bbox: tuple[int, int, int, int] | None = None
    warmup_runs: int = 10
    benchmark_runs: int = 50


@dataclass(frozen=True)
class FramePredictionSummary:
    """Structured per-frame prediction output for overlay rendering and FPS logging."""

    frame_index: int
    patch_predictions: Sequence[PredictionResult]
    inference_ms: float
    fps: float


class RealtimeTerrainPredictor:
    """TODO: Orchestrate patch extraction, batch inference, and latency/FPS tracking."""

    def __init__(self, predictor: BasePatchPredictor, config: RealtimeConfig) -> None:
        """Store validated patch predictor and realtime inference configuration."""
        self.predictor = predictor
        self.config = config

    def predict_frame(self, rgb_frame: Any, frame_index: int = 0) -> FramePredictionSummary:
        """TODO: Extract 64x64 patches (optionally inside ROI) and run batch prediction."""
        raise NotImplementedError(
            "TODO: implement frame-to-patch extraction and batch inference in realtime_predictor."
        )

    def run_video_stream(self, source: str | int) -> None:
        """TODO: Process video file or camera stream and render patch overlay + FPS."""
        raise NotImplementedError(
            "TODO: implement video/camera stream loop after component predictors are ready."
        )
