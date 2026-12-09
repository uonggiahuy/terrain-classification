---
name: ensemble-learning
description: Combine predictions from trained KNN, SVM, Random Forest, and Custom CNN models using Hard Voting, Soft Voting, or Weighted Soft Voting with validation-only tuning and probability alignment. Use for ensemble design, training, and evaluation.
---

# Ensemble Learning (KNN + SVM + Random Forest + Custom CNN)

## Prerequisites & Compatibility Gate
- Before building or evaluating an official Ensemble, verify that all enabled component models (`knn`, `svm`, `random_forest`, `cnn`):
  1. Have real trained checkpoints and valid `metadata.json`.
  2. Share the same 5-class taxonomy and canonical class mapping (`configs/dataset.yaml`).
  3. Were trained and validated on the **same leakage-free sequence split** (`rugd_seq_split_v2`).
  4. Align sample predictions strictly by `patch_path` (never by raw row index if splits/orders differ).

## Integration & Combination Workflow
Orchestrate in `src/training/train_ensemble.ipynb` using `src/models/ensemble.py` and `configs/ensemble.yaml`:
1. **Load & Validate:** Load component predictors via `src/inference/model_loader.py` implementing `BasePatchPredictor`.
2. **Class-Name Probability Alignment:** Align every model's `probabilities` dictionary by class name (`grass`, `dirt`, `gravel`, `rock`, `asphalt`) before aggregating—never concatenate raw index vectors directly.
3. **Probability Calibration:** Ensure SVM has valid probability outputs (`probability=True` or `CalibratedClassifierCV` fitted on Train/CV) and inspect CNN/ML calibration on Validation before Soft Voting.
4. **Candidate Methods (do not pre-select winner):**
   - `hard_voting`: majority class vote across component models (with deterministic tie-breaking).
   - `soft_voting`: unweighted mean of class-aligned probabilities.
   - `weighted_soft_voting`: weighted mean of class-aligned probabilities.
5. **Validation-Only Tuning:** Tune ensemble method and model weights strictly on the shared **Validation** set optimizing `macro_f1`. **Never** use the Test set to select ensemble rules, weights, or calibration parameters.
6. **Honest Final Evaluation:** Evaluate the locked Ensemble once on the shared **Test** set and compare against all 4 component models (Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, Per-class metrics, Confusion Matrix, and combined inference latency). Never assume Ensemble outperforms CNN or individual models without measured results.
7. **Artifacts:** Save chosen configuration and `metadata.json` under `checkpoints/ensemble/<experiment_id>/`, metrics under `results/metrics/ensemble/<experiment_id>/`, and use `src/inference/infer_ensemble.ipynb` for inference.
