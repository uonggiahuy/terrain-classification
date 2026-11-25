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
