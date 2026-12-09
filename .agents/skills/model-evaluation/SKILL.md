---
name: model-evaluation
description: Conduct leakage-safe, comparable evaluation across KNN, SVM, Random Forest, Custom CNN, and Ensemble models using unified metrics, confusion matrices, and latency benchmarks. Use for model comparison and error analysis.
---

# Model Evaluation & Fair Comparison

## Fair Comparison & Anti-Leakage Rules
- **Permitted Differences:** Models may use different training sample counts (e.g., CNN Reduced vs CNN Full vs Traditional ML Full), different sampling/class-balancing strategies, different augmentations, different feature spaces (1,822-d HSV+LBP+HOG vs 64×64 RGB), and different hyperparameters.
- **Mandatory Alignment:** All compared models (and Ensemble) MUST share:
  1. The same 5 terrain class definitions and canonical class mapping (`configs/dataset.yaml`).
  2. The same leakage-free Validation and Test sets (`rugd_seq_split_v2`), indexed by `patch_path`.
  3. The same evaluation protocol and latency measurement rules.
- **Strictly Forbidden:** Never compare metrics across models evaluated on different Test splits and declare one superior. Never use Test data to tune hyperparameters, probability calibration, or ensemble weights.

## Required Metrics & Artifacts
Report all of the following using `src/evaluation/metrics.py` and `visualization.py`, orchestrated in `src/evaluation/compare_models.ipynb`:
- Overall **Accuracy** and **Balanced Accuracy**.
- **Macro-F1** (primary selection metric under severe class imbalance) and **Weighted-F1**.
- **Per-class Precision, Recall, and F1** for all 5 classes (`grass`, `dirt`, `gravel`, `rock`, `asphalt`).
- **Confusion Matrix** (raw counts and row-normalized).
- **Training time** and **per-patch / batch inference latency** (hardware, device, batch size, warmup documented).
- **Error analysis:** Inspect representative misclassified patches and class confusion pairs (e.g., `dirt` vs `gravel` vs `rock`), accounting for dataset imbalance (only 1 sequence per split for `rock`, scarce `dirt`).
- **Ensemble evaluation:** Compare Ensemble honestly against all 4 component models on the exact same held-out Test set; never assume Ensemble outperforms CNN or classical ML without measured evidence.
- Store small summaries in `results/metrics/<model>/<experiment_id>/`, PNG plots in `results/figures/<experiment_id>/`, and small prediction tables in `results/predictions/<experiment_id>/`.
