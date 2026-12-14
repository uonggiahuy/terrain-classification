---
name: traditional-ml-experiments
description: Train, tune, and interpret KNN, SVM, and Random Forest classifiers on 1,822-d terrain features inside local Jupyter notebooks with leakage-safe sklearn pipelines. Use for classical ML training and tuning.
---

# Traditional ML Experiments (KNN, SVM, Random Forest)

## Owners & Entrypoints
- **KNN (Dũng):** `src/models/knn.py`, `configs/knn.yaml`, `src/training/train_knn.ipynb`, `src/inference/infer_knn.ipynb`.
- **SVM (Phúc):** `src/models/svm.py`, `configs/svm.yaml`, `src/training/train_svm.ipynb`, `src/inference/infer_svm.ipynb`.
- **Random Forest (Phúc):** `src/models/random_forest.py`, `configs/random_forest.yaml`, `src/training/train_random_forest.ipynb`, `src/inference/infer_random_forest.ipynb`.
- **Notebook-First Policy:** Training and tuning MUST run sequentially inside `src/training/train_<model>.ipynb` (do NOT create `train_knn.py`, `train_svm.py`, or `train_random_forest.py` to replace notebooks). Shared model/pipeline helpers live in `src/models/`.

## Data, Splitting & Sampling Rules
- Load precomputed 1,822-d raw unscaled HSV+LBP+HOG features from `data/rugd_hard_surface_data/features.npz` via `src/training/feature_table.py` (`load_variant`); rows follow `manifest.csv` order and the split is `rugd_seq_split_v2`. Shared by KNN, SVM, and Random Forest. Do NOT apply undersampling unless explicitly studying it as an ablation.
- Fit all scalers (`StandardScaler` for KNN/SVM; optional/none for RF), feature selectors, and class-balancing transforms strictly on Train. Tune hyperparameters strictly on Validation using `macro_f1`; evaluate Test only once after locking the final config.

## Model & Ensemble Readiness Requirements
- **SVM Soft Voting Requirement:** Standard SVC does not output calibrated probabilities by default. Enable valid probability estimation (`probability=True` or `CalibratedClassifierCV` fitted on Train/CV) before using SVM in Soft Voting or Weighted Soft Voting Ensemble.
- Save the entire fitted `Pipeline` (`checkpoints/<model>/<experiment_id>/<model>.joblib`) plus complete `metadata.json` (including `split_identifier`, `class_to_index`, `feature_configuration`, `seed`, `validation_metrics`, and library versions).
- Report Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, per-class Precision/Recall/F1, Confusion Matrix, training time, and inference latency.
