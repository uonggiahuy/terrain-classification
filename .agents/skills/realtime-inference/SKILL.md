---
name: realtime-inference
description: Build and benchmark the realtime camera/video terrain patch inference pipeline (frame capture, ROI/64x64 patch extraction, batch prediction, overlay visualization, and FPS measurement). Use for realtime video or camera inference tasks.
---

# Realtime Camera & Video Inference

## Pipeline Architecture
`Camera/Video Frame (RGB) -> Optional ROI Crop -> 64x64 Patch Extraction -> Batch Model/Ensemble Prediction -> Overlay Visualization & FPS Logging`

Implement shared components in `src/inference/patch_predictor.py` and `src/inference/realtime_predictor.py`, driven by `configs/inference.yaml`.

## Technical Requirements
- **Scope Accuracy:** This pipeline performs **patch-level terrain classification** on `64x64` tiles/grid cells. **Never** misrepresent it as pixel-level semantic segmentation.
- **Color Space Safety:** OpenCV video/camera frames arrive in BGR; convert explicitly to RGB `uint8` before calling `FeatureExtractor` or CNN transforms.
- **ROI & Patch Extraction:** Support optional `roi.bbox` cropping (e.g., ground plane ahead of the robot) and configurable `patch_stride` (default `64`) without implicit distortion/resizing of `64x64` patches unless explicitly documented.
- **Batch Inference:** Group patches per frame into a single batch (`batch_size` from `configs/inference.yaml`) for CNN GPU throughput and vectorized Traditional ML scoring rather than looping single-patch calls unnecessarily.
- **Confidence & Visualization:** Support optional `confidence_threshold` (e.g., flagging low-confidence/uncertain patches as `unknown` in visualization only), rendering class color overlays, predicted labels, confidence scores, and live FPS.
- **Performance Benchmarking:** Measure end-to-end frame latency (separating frame preprocessing/patch slicing, feature extraction if ML, model forward pass, and rendering) with `time.perf_counter()`, warmup runs, and `torch.cuda.synchronize()` when using CUDA. Report FPS honestly alongside hardware, resolution, patch count per frame, and selected model (`cnn` vs `knn`/`svm`/`rf` vs `ensemble`).
