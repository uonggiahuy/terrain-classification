---
name: model-inference
description: Load terrain model checkpoints, validate metadata, build inference notebooks and measure prediction latency consistently with training. Use for KNN, SVM, Random Forest or CNN prediction; excludes training and application development.
---

# Terrain model inference

- Implement shared loading in `src/inference/model_loader.py`, prediction in `predictor.py`; orchestrate the 12-step template in `infer_<model>.ipynb`. Call preprocessing/features/models modules instead of copying their logic.
- Resolve paths from project root using pathlib and `configs/<model>.yaml`. Select an explicit run ID for multi-run artifacts. Missing model or metadata must direct the user to `src/training/train_<model>.ipynb`; never manufacture a checkpoint or train as a fallback.
- Before deserializing a trusted artifact, validate model name, class names/class-to-index mapping, dataset version/split ID, patch size, feature configuration/order, preprocessing, architecture for CNN, hyperparameters, seed, validation metrics, timestamp, Git SHA and package versions. Reject inconsistent or missing required fields with actionable errors; do not silently guess transformations. Follow README metadata contract.
- For sklearn, load the entire fitted pipeline with joblib; reuse any saved scaler and learned transforms. Never fit preprocessing again during inference or adjust parameters using test data.
- For CNN, reconstruct the recorded architecture, load state_dict on the chosen device, apply recorded RGB resize/normalization, call model.eval() and use inference_mode(). Apply no training augmentations.
- New images need no masks for prediction; ground-truth evaluation requires verified masks. Preserve patch coordinates/edge policy and decode IDs using saved mapping. Never present predictions as verified labels.
- Measure latency with perf_counter after warmup and repeated runs; report patch size, batch size, device, hardware and library versions. Separate load, preprocessing/feature and prediction times; synchronize CUDA around GPU timing.
- Save small prediction summaries in `results/predictions/<run_id>/` and figures in `results/figures/<run_id>/`; use exclusive run directory creation. Large arrays and checkpoints stay outside Git with retrieval instructions.
- Validate imports and notebook formatting/execution offline without data or real checkpoints for scaffold tasks. At that stage keep loader/predictor as documented TODO modules; missing-artifact guidance should still work and no fake predictions should be produced.
