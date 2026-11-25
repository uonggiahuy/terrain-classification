---
name: terrain-feature-engineering
description: Implement and explain Color Histogram, Local Binary Patterns (LBP), and Histogram of Oriented Gradients (HOG) descriptors for terrain patches with deterministic vector outputs. Use for hand-crafted feature experiments.
---

# Terrain feature engineering

1. Define a typed, testable feature interface `extract_features(rgb_patch, config) -> 1D numeric array`.
2. Color Histogram: document color space (RGB/HSV), channel bins, normalization and output dimension. Ensure consistent input image conversion.
3. LBP: document grayscale conversion, `P`, radius `R`, method and histogram normalization. Use fixed-length representation.
4. HOG: document image size, orientations, pixels-per-cell, cells-per-block, channel/grayscale choice and vector dimensions.
5. Provide isolated feature sets (`color`, `lbp`, `hog`) and concatenated combinations with explicit, versioned feature configuration and column order.
6. Never fit a `StandardScaler` using validation or test. Use sklearn `Pipeline` or training-fitted transforms, keep RF scaling optional and document why.
7. Save compact metadata with vector dimensions, source split ID, preprocessing version and feature configuration; large caches stay untracked by Git.
8. Test determinism, finite numeric values, expected lengths, shape mismatches, uniform-texture edge cases and train/validation/test consistency.
9. For teaching value, supply visualization of feature distributions and explanation of which terrain cues each descriptor captures.

## Acceptance
Reproducible feature matrices and clean, documented interfaces usable by KNN/SVM/RF without model-specific copies.

## Architecture integration
Implement descriptors in `src/features/color_histogram.py`, `lbp.py`, `hog.py`; compose only in `feature_extractor.py`. `configs/features.yaml` defines ordering and conventions; record output dimension once verified. Training and inference call the same code; `experiments/feature_analysis.ipynb` explains ablations rather than duplicating extraction. Cache feature arrays outside Git, preserve feature version/order in checkpoint metadata. Architecture-only tasks create docstrings/TODOs, not algorithms.
