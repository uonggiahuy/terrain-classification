---
name: rugd-data-pipeline
description: Manage the preprocessed RUGD 64x64 RGB patch dataset, Traditional ML and CNN manifest branches, scene-safe splits, and data leakage audits. Use for dataset loading, manifest checks, and split verification.
---

# RUGD Dataset & Patch Pipeline

## Source Dataset & Strict Prohibitions
- The canonical dataset `rugd_hard_surface_v1` is already prepared at `data/rugd_hard_surface_data/` (173,180 PNG patches across 18 sequences, 4 classes: `grass`, `gravel`, `hard_surface` [RUGD `asphalt` + `concrete`], `mulch`; `purity >= 0.80`; `seed = 42`).
- **Do NOT** re-download RUGD, re-run patch extraction, delete/overwrite/mass-copy patches, alter patch labels/sizes, or create separate physical image folders per algorithm.

## Two Data Branches
1. **Traditional ML Branch (KNN, SVM, Random Forest):** precomputed 1,822-d raw unscaled features in `features.npz`, rows in `manifest.csv` order.
2. **CNN Branch (Custom PyTorch CNN):** reads 64×64 RGB patches directly through a custom PyTorch `Dataset` driven by `manifest.csv`. No reduced manifest exists (`cnn_variants.reduced.manifest: null`).

Both branches share split `rugd_seq_split_v2`: Train 102,431 / Val 32,940 / Test 37,809.

## Mandatory Split & Leakage Rules
- **Always** read the `split` column (`train`, `val`, `test`) from the manifest CSV as the single source of truth.
- **Never** infer split from directory names inside `patch_path`.
- **Never** use `torchvision.datasets.ImageFolder` or `random_split` to determine CNN splits.
- Verify sequence-level and frame-level non-overlap across `train`, `val`, and `test`, and verify shared class mapping (`configs/dataset.yaml`) before training.
