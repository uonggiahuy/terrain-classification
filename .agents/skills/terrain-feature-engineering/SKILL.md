---
name: terrain-feature-engineering
description: Reuse and validate the existing 1,822-d Color Histogram (HSV), LBP, and HOG feature pipeline for Traditional ML terrain patches. Use for feature loading, verification, and inference feature extraction.
---

# Terrain Feature Engineering (HSV + LBP + HOG)

## Reuse Existing Feature CSV & Modules
- The repository already implements deterministic 64×64 RGB feature extraction in `src/features/`:
  - `color_histogram.py`: Pillow HSV, 16 bins/channel, range `[0, 256)`, per-channel L1 normalization → 48 dims (`hsv_h_00..15`, `hsv_s_00..15`, `hsv_v_00..15`).
  - `lbp.py`: Pillow grayscale `L`, uniform LBP (`P=8`, `R=1`), 1-pixel border cropped, 10 L1-normalized bins → 10 dims (`lbp_00..09`).
  - `hog.py`: Pillow grayscale `L`, 9 orientations, `8x8` cell, `2x2` block, `L2-Hys`, `transform_sqrt=False` → 1,764 dims (`hog_0000..1763`).
  - `feature_extractor.py`: concatenates HSV → LBP → HOG into `float32` vector of shape `(1822,)` matching `configs/features.yaml`.
  - `dataset_features.py`: chunked audit and streaming NPY export.
- **Do NOT** re-run feature extraction on the 136,060 RUGD patches: `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv` (aligned to `rugd_seq_split_v2`, raw unscaled HSV/LBP/HOG shared across KNN, SVM, and Random Forest) is verified valid with 0/136,060 vector differences vs legacy CSV and `0.0` float32 diff between `FeatureExtractor` and `rugd_features.py`.
- **Do NOT** modify stored feature values in `features_hsv_lbp_hog_new_split.csv` or legacy `features_hsv_lbp_hog-001.csv`.

## Leakage-Safe Preprocessing & Inference Consistency
- Never fit `StandardScaler`, PCA, feature selection, or resampling on Validation or Test data; fit transforms strictly on Train inside a `sklearn.pipeline.Pipeline`.
- Random Forest does not require feature scaling (document this choice).
- During static, realtime, or simulation inference, Traditional ML predictors must call the shared `FeatureExtractor` on RGB uint8 `64x64x3` patches (converting OpenCV BGR to RGB first) so feature order and dimensions match training exactly.
- `src/features/dataset_features.py` supports logical `v2` splits whose physical `patch_path` directory still carries `v1` folder names, while preserving strict sequence/frame leakage checks.
