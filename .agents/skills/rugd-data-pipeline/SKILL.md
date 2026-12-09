---
name: rugd-data-pipeline
description: Manage the preprocessed RUGD 64x64 RGB patch dataset, Traditional ML and CNN manifest branches, scene-safe splits, and data leakage audits. Use for dataset loading, manifest checks, and split verification.
---

# RUGD Dataset & Patch Pipeline

## Source Dataset & Strict Prohibitions
- The source 64×64 RGB patch dataset is already prepared at `data/datasets/rugd_data/` (136,060 PNG patches across 18 sequences, 5 classes: `grass`, `dirt`, `gravel`, `rock` [from `rock-bed`], `asphalt`; `purity >= 0.80`; `seed = 42`).
- **Do NOT** re-download RUGD, re-run patch extraction, delete/overwrite/mass-copy patches, alter patch labels/sizes, or create separate physical image folders per algorithm.
- **Do NOT** re-run undersampling for CNN.

## Two Data Branches
1. **Traditional ML Branch (KNN, SVM, Random Forest):**
   - Uses precomputed 1,822-d raw unscaled hand-crafted features in `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv`, which is verified aligned to `rugd_seq_split_v2` (`sequence_splits_new.csv`, 0 leakage).
   - Keep `data/datasets/features_hsv_lbp_hog-001.csv` untouched as a legacy `v1` archive; do NOT use it as default for new training.
   - Traditional ML models are NOT required to use CNN's undersampled training set.
2. **CNN Branch (Custom PyTorch CNN):**
   - Reads 64×64 RGB patches directly via a Custom PyTorch `Dataset` driven by CSV manifests in `data/datasets/results_CNN/rugd_cnn_output/`:
     - **Full:** `manifest_full.csv` (79,392 train patches in `v2`).
     - **Reduced:** `manifest_reduced.csv` (34,138 train patches with `caps={"grass": 15000, "gravel": 8000}`, `per_frame_cap=8`, `seed=42`; identical `val=26,350` and `test=30,318` as Full and Traditional ML).

## Mandatory Split & Leakage Rules
- **Always** read the `split` column (`train`, `val`, `test`) from the manifest CSV as the single source of truth.
- **Never** infer split from directory names inside `patch_path` (e.g., `patches/val/grass/creek/...png` has `split=train` in `manifest_full.csv`).
- **Never** use `torchvision.datasets.ImageFolder` or `random_split` to determine CNN splits.
- Verify sequence-level and frame-level non-overlap across `train`, `val`, and `test`, and verify shared class mapping (`configs/dataset.yaml`) before training.
