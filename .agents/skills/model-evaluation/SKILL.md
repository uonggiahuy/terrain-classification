---
name: model-evaluation
description: Verify leakage-safe terrain-classification evaluation, compare KNN/SVM/Random Forest/CNN, inspect confusion matrices, and prepare honest reports and demo results. Use for metrics, error analysis, and final review.
---

# Evaluation and communication

1. Audit label mappings, scene splits, train-only fitted transformations, no test-driven tuning, and same held-out test cases across all models.
2. Calculate Accuracy, per-class Precision, Recall, F1, Macro-F1 and confusion matrices with explicit class order and zero-division behavior.
3. Report confusion matrix both as counts and (if useful) row-normalized values. Inspect representative mistaken patches, especially texture-similar pairs if verified by data.
4. Compare quality, feature family, model size, model-fitting time and per-patch inference latency under a consistent measurement protocol. Include hardware and image size.
5. Use bounded ablations for Color Histogram, LBP, HOG and combinations. Describe hyperparameter effects, uncertainty and possible confounders.
6. Save each experiment's config, seed, split, metrics, code revision and notes. Never invent metric values or claim CNN is superior without measurements.
7. Inference must apply the same preprocessing, feature order, scaler and class mapping as training. Demonstrate on new sample images, not cherry-picked train patches.
8. For the instructor prepare: 8–12 page report, 10–15 slide presentation, 3–5 minute demo/video, code and reproducibility instructions. All members explain pipeline and personal contributions.
9. Optional K-Means: do not use ground-truth labels while clustering; use labels only post-hoc for ARI/NMI and cluster interpretation. Clusters are not guaranteed to match terrain classes.

## Acceptance
A comparable metrics table, class-wise failure analysis, reproducible inputs, and conclusions focused on scientific understanding rather than leaderboard performance.

## Architecture integration
Keep reusable calculations in `src/evaluation/metrics.py` and plots in `visualization.py`; orchestrate in `compare_models.ipynb`. Store per-model run summaries in `results/metrics/<model>/<run_id>/`, PNG plots in `results/figures/<run_id>/`, and small prediction summaries in `results/predictions/<run_id>/`. Use unique run IDs and fail rather than overwrite. Record hyperparameters, quality, train/inference time, learning curves (CNN), feature ablations and interpretation. Track only small reviewed files; larger arrays/artifacts are external. Scaffold templates contain TODOs and no fabricated metrics/outputs. Inference notebooks call the same evaluated modules; backend/frontend remain README-only reserved directories.
