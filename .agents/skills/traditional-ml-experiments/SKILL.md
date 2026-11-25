---
name: traditional-ml-experiments
description: Build, tune, and interpret KNN, SVM, and Random Forest classifiers on fixed-length terrain features with leakage-safe sklearn pipelines. Use for classical ML training and comparison.
---

# Traditional ML experiments

## Common rules
- Use only training split for fitting; validation for model/feature/hyperparameter selection; untouched test for the final one-time evaluation.
- Use stratified/group-aware validation if multiple source sequences are present and train data supports it; retain scene independence.
- Log train/validation Macro-F1, Accuracy, per-class metrics, training time, inference time, config and random seeds.
- Compare feature ablations on exactly the same split and classes; do not claim accuracy wins if metrics are not comparable.

## KNN — Dũng
- Grid: `n_neighbors` 1,3,5,7,11; metrics `euclidean`, `manhattan`; `weights` `uniform`, `distance`.
- Explain vote mechanism, distance sensitivity, k bias-variance tradeoff, effect of scaling and inference cost.

## SVM — Phúc
- Compare `linear` and `rbf`; explore sensible log-scale values of `C` and `gamma` for RBF.
- Use a scaler fitted only on train. Discuss margin, support vectors, underfit/overfit and fit-time costs.

## Random Forest — Phúc
- Explore `n_estimators`, `max_depth`, `min_samples_split` with fixed seed and appropriate resource limits.
- Discuss ensemble voting, tree diversity, overfitting and feature importance limitations for correlated HOG/LBP bins.

## Deliverables
Config-driven model objects, saved compact model artifacts outside Git, hyperparameter result tables, reproducibility notes and evidence-backed conclusions.

## Notebooks and artifact contract
Use `src/models/{knn,svm,random_forest}.py`, corresponding `configs/<model>.yaml`, and `src/training/train_<model>.ipynb`. Keep the 16-step teaching template (theory through run summary), with model-specific parameter studies, validation selection and plots; notebook code orchestrates shared modules. Read seed/split from dataset.yaml and feature order from features.yaml.
Save the complete fitted sklearn pipeline with joblib under `checkpoints/<model>/<run_id>/model.joblib` plus `metadata.json`. Include metadata fields required by README; inference must reuse fitted scalers. Create unique run folders with exist_ok=False; small measured summaries go in `results/metrics/<model>/<run_id>/`, figures in `results/figures/<run_id>/`. Do not generate dummy weights/metrics. Hand off module, training/inference notebooks, config, real checkpoint via external storage, metadata, metrics/plots, interpretation and reproduction instructions. Use model-inference for the loading/prediction workflow.
