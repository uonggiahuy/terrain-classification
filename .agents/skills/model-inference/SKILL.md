---
name: model-inference
description: Load validated model checkpoints, enforce standardized 64x64 RGB patch prediction outputs across Traditional ML, CNN, and Ensemble, and measure inference latency. Use for static inference and model adapter implementation.
---

# Standardized Model Inference

## Standardized Input/Output Contract
All predictors (`knn`, `svm`, `random_forest`, `cnn`, `ensemble`) implement `BasePatchPredictor` in `src/inference/patch_predictor.py`:
- **Raw Input:** `64x64` RGB `uint8` patch (OpenCV BGR callers must convert to RGB first).
  - Traditional ML branch: `RGB patch -> FeatureExtractor (1822-d) -> fitted sklearn Pipeline -> output`.
  - Custom CNN branch: `RGB patch -> recorded CNN normalization transform -> PyTorch model.eval() -> output`.
- **Standard Output (`PredictionResult`):**
  - `predicted_class`: `str`
  - `predicted_class_index`: `int` (canonical mapping from `configs/dataset.yaml`)
  - `confidence`: `float | None`
  - `probabilities`: `dict[str, float] | None` (keyed by class name, aligned before Soft Voting)

## Probability & Mapping Safety
- **Never** assume sklearn's internal `classes_` order matches PyTorch's output indices. Always map outputs via saved `class_names` / `class_to_index` in `metadata.json`.
- Uncalibrated confidence/softmax values must NOT be interpreted as calibrated real-world probabilities.
- SVM (or any model without native calibrated probabilities) must use a valid probability/calibration method before Soft Voting.

## Checkpoint Loading & Latency Measurement
- Validate `metadata.json` (model name, class mapping, `split_identifier`, `patch_size=64`, feature config/order or CNN architecture + normalization, seed, package versions) in `src/inference/model_loader.py` before deserializing. Never silently guess missing transforms or fit scalers at inference time.
- Missing checkpoints must instruct the user to run `src/training/train_<model>.ipynb`; never synthesize dummy checkpoints.
- Benchmark latency with `time.perf_counter()` after warmup and repeated runs, separating load, preprocessing/feature extraction, and model forward/predict times (calling `torch.cuda.synchronize()` around GPU timing).
