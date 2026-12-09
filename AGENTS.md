# Terrain Classification Project — Agent Operating Rules

## 1. Project Overview
Applied Machine Learning final course project: **Robot Terrain Classification using Machine Learning, Deep Learning, and Ensemble Learning in NVIDIA Isaac Sim** (`terrain-classification`).
The project classifies 64×64 RGB terrain patches from the **RUGD Dataset** into 5 terrain classes: `grass`, `dirt`, `gravel`, `rock`, and `asphalt`.

## 2. Project Objectives
1. Train and evaluate four supervised component models: **KNN**, **SVM**, **Random Forest**, and **Custom PyTorch CNN**.
2. Compare component models under a leakage-safe, comparable evaluation protocol.
3. Build **Ensemble Learning** combining component predictions (voting/weighting chosen empirically on Validation).
4. Build static patch inference and **realtime camera/video inference** pipelines.
5. Integrate the terrain classification pipeline with a simulated robot RGB camera in **NVIDIA Isaac Sim** and demonstrate live terrain recognition.

## 3. Project Scope
- **In Scope:** Patch-level terrain classification (64×64 RGB patches), supervised ML/DL/Ensemble training, evaluation, realtime patch overlay inference, and Isaac Sim robot camera demo.
- **Out of Scope (Current Phase):** Pixel-level semantic segmentation, Reinforcement Learning, SLAM, autonomous navigation, robot path planning, Docker/Kubernetes/microservices/cloud servers, and expanding `src/backend/` or `frontend/` beyond README placeholders.

## 4. Team Responsibilities
- **Uông Gia Huy (Team Leader):** Architecture & progress management, Custom CNN (`src/models/cnn.py`, `src/training/train_cnn.ipynb`, `src/inference/infer_cnn.ipynb`), CNN training/validation/evaluation/tuning, Ensemble & system integration coordination.
- **Bùi Mạnh Dũng:** RUGD data preprocessing, patch extraction, data sampling, hand-crafted feature extraction (HSV, LBP, HOG), KNN (`src/models/knn.py`, `src/training/train_knn.ipynb`, `src/inference/infer_knn.ipynb`).
- **Đinh Văn Phúc:** SVM & Random Forest (`src/models/svm.py`, `src/models/random_forest.py`, corresponding train/infer notebooks), model evaluation/comparison, NVIDIA Isaac Sim environment preparation.
- **Joint Coordination:** Ensemble Learning, realtime inference, and Isaac Sim system integration require team coordination; do not reassign detailed ownership without explicit confirmation.

## 5. Repository Architecture
- `configs/`: Configuration-driven YAML files (`dataset.yaml`, `features.yaml`, `knn.yaml`, `svm.yaml`, `random_forest.yaml`, `cnn.yaml`, `ensemble.yaml`, `inference.yaml`, `simulation.yaml`).
- `data/`: `raw/`, `processed/`, `splits/`, and preserved `datasets/` (`rugd_data/`, `results_ML/rugd_knn_output/`, `results_CNN/rugd_cnn_output/`, plus legacy `v1` archive `features_hsv_lbp_hog-001.csv`).
- `src/`: Independent Python modules in `preprocessing/`, `features/`, `models/`, `evaluation/`, `inference/` (including `patch_predictor.py`, `realtime_predictor.py`), `simulation/` (Isaac Sim scaffold), notebook entrypoints in `training/`, `inference/`, `evaluation/compare_models.ipynb`, and reserved `backend/`.
- `checkpoints/<model>/<experiment_id>/`: Fitted sklearn pipelines (`model.joblib`), PyTorch weights (`model.pth`), Ensemble configs, and `metadata.json`.
- `results/`: `metrics/<model>/<experiment_id>/`, `figures/<experiment_id>/`, `predictions/<experiment_id>/`.
- `experiments/`, `reports/`, `tests/`, `frontend/` (reserved README only).

## 6. Dataset Conventions
- Source 64×64 RGB patches already reside at `data/datasets/rugd_data/` (136,060 PNG patches, 18 sequences, purity ≥ 0.80, `rock` mapped from `rock-bed`, seed 42).
- **Never** re-download RUGD, re-run patch extraction, delete/overwrite/mass-copy patches, change patch labels/sizes, or create duplicate physical image directories per model.
- Both branches share the same underlying 64×64 patch source, while allowing branch-specific training sample subsets.

## 7. Traditional ML Data Pipeline
- KNN, SVM, and Random Forest use `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv` (136,060 rows × 1,822 raw unscaled features: 48 HSV + 10 LBP + 1,764 HOG aligned to `rugd_seq_split_v2`) and the deterministic `src/features/` modules.
- Retain `data/datasets/features_hsv_lbp_hog-001.csv` read-only as a legacy `v1` archive; do **NOT** use it as the default for new training.
- **Do NOT** re-run feature extraction or modify stored CSV feature values.
- **Do NOT** apply CNN's undersampling rules to Traditional ML or force Traditional ML to match CNN's training sample count.
- Fit `StandardScaler` (KNN/SVM), feature selection, or resampling strictly on Train inside a `sklearn.pipeline.Pipeline`.

## 8. CNN Data Pipeline
- Custom PyTorch CNN receives 64×64 RGB patches directly (never hand-crafted HSV/LBP/HOG vectors).
- Implement a Custom PyTorch `Dataset` reading CSV manifests in `data/datasets/results_CNN/rugd_cnn_output/` (`manifest_full.csv`, `manifest_reduced.csv`).
- **Always** use the manifest `split` column (`train`, `val`, `test`) as the source of truth—**never** infer split from directory names inside `patch_path`, and **never** use `ImageFolder` or `random_split`.
- Apply augmentation strictly on `train`; do not use pretrained models as the default baseline.

## 9. Dataset Variants
- **CNN Full (`manifest_full.csv`):** Full training split under the new sequence split (`rugd_seq_split_v2`).
- **CNN Reduced (`manifest_reduced.csv`):** Train-only undersampled variant (`caps={grass: 15000, gravel: 8000}`, `per_frame_cap=8`, `seed=42`) with identical Validation and Test splits as Full.
- **Do NOT** re-run undersampling; treat `manifest_full.csv` and `manifest_reduced.csv` as read-only inputs.

## 10. Class Mapping Conventions
- Canonical shared mapping in `configs/dataset.yaml`: `asphalt: 0`, `dirt: 1`, `grass: 2`, `gravel: 3`, `rock: 4`.
- **Never** assume sklearn and PyTorch internal class indices match; always store `class_names` and `class_to_index` in `metadata.json` and align predictions/probabilities by class name during evaluation and Ensemble aggregation.

## 11. Data Leakage Prevention
- Split source sequences into `train`/`val`/`test` *before* patch extraction; keep every sequence and frame in exactly one split.
- **Audit Status (RESOLVED — 2026-12-03):** Re-audit confirmed `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv` uses the exact same `rugd_seq_split_v2` (`sequence_splits_new.csv`) as CNN `manifest_full.csv` and `manifest_reduced.csv`, with **0 leakage** across `patch_path`, `sequence`, and `(sequence, frame)` and identical shared Validation (26,350) and Test (30,318) sets. See `reports/dataset_reaudit_v2.md` and `reports/dataset_compatibility_audit.md`.
- Physical folder names in `patch_path` still contain legacy `v1` splits on 41,713 rows; always use the logical `split` column in CSV/manifest as source of truth. Do not silently overwrite teammates' splits or source CSVs.

## 12. Notebook-First Training Policy
- All model training and tuning MUST run sequentially in local Jupyter Notebooks (`src/training/train_{knn,svm,random_forest,cnn,ensemble}.ipynb`).
- **Do NOT** create `train_knn.py`, `train_svm.py`, `train_random_forest.py`, or `train_cnn.py` to replace notebooks.
- Notebooks orchestrate reusable modules in `src/`; provide Vietnamese Markdown explanations with English code identifiers. No Google Colab dependency; prefer local Python (`ML-terrain`) + CUDA GPU when available.

## 13. Model Checkpoint Conventions
- Store runs under `checkpoints/<model>/<experiment_id>/` using exclusive directory creation (`exist_ok=False`), containing `model.joblib` (sklearn pipeline) or `model.pth` (PyTorch `state_dict`) or `ensemble_config.json`, plus `metadata.json`.
- Metadata must record model name, `class_names`, `class_to_index`, `dataset_version`, `split_identifier`, `dataset_variant`, `patch_size`, feature/normalization/architecture config, hyperparameters, `seed`, `validation_metrics`, timestamp, Git SHA, and package versions. Never fabricate checkpoints or overwrite old runs.

## 14. Experiment Tracking Conventions
- Save outputs under `results/metrics/<model>/<experiment_id>/`, `results/figures/<experiment_id>/`, and `results/predictions/<experiment_id>/`.
- Record training history, evaluation metrics, classification report, confusion matrix, training time, inference latency, and config snapshot. Track only small reviewed CSV/JSON/PNG/MD files in Git.

## 15. Evaluation Protocol
- Tune hyperparameters and select models strictly on **Validation** using `macro_f1`; evaluate the held-out **Test** set once after locking final configurations.
- Report Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, per-class Precision/Recall/F1, Confusion Matrix, training time, and inference latency (with warmup, repeated runs, and CUDA sync on GPU).
- Never compare models evaluated on different Test splits or assume CNN/Ensemble wins without empirical measurements.

## 16. Ensemble Integration Conventions
- Standardize all predictors via `BasePatchPredictor` (`src/inference/patch_predictor.py`) returning `{predicted_class, predicted_class_index, confidence, probabilities}` for 64×64 RGB inputs.
- Align probabilities by class name, require valid probability calibration (especially SVM) before Soft Voting, tune candidate voting/weighting methods strictly on shared Validation, and evaluate once on shared Test.

## 17. Realtime Inference Conventions
- Pipeline (`src/inference/realtime_predictor.py`, `configs/inference.yaml`): `Camera/Video Frame -> Optional ROI -> 64x64 Patch Extraction -> Batch Prediction -> Overlay & FPS`.
- Convert OpenCV BGR frames to RGB explicitly; measure latency and FPS honestly; label outputs clearly as patch-level terrain classification (not pixel-level semantic segmentation).

## 18. Isaac Sim Integration Conventions
- Check installed Isaac Sim version, Python compatibility, and robot/camera USD assets before writing simulator API code (`src/simulation/`, `configs/simulation.yaml`).
- Keep Isaac Sim dependencies isolated from `ML-terrain` if incompatible. Never auto-install Isaac Sim or auto-download robot assets.

## 19. Coding Standards
- Python 3.11+, `src` package, type hints and docstrings for public classes/functions, relative paths via `pathlib` and `configs/*.yaml` (no hard-coded home/Colab paths or secrets).
- Keep scaffold modules import-safe with zero side effects on import.

## 20. Testing Requirements
- Write offline unit/smoke tests with synthetic RGB/mask/feature data (no external dataset, network, or Isaac Sim required in CI).
- Validate nbformat v4, clean notebook outputs, sequential template execution, YAML schemas, `.gitignore` rules, and `compileall`.

## 21. File Modification Rules
- Preserve teammates' existing code, notebooks, datasets (`data/datasets/`), and `reports/feature_dataset_audit.md` unless explicitly tasked and coordinated.
- Leave unimplemented components clearly marked `TODO` / `Not Implemented`. Keep `src/backend/` and `frontend/` as README-only placeholders.

## 22. Git Safety Rules
- Inspect `git status`, branches, and remotes before editing. Never use `git reset --hard`, `git clean`, or force push, and never commit data bytes, model weights, videos, USD assets, or secrets.
- Work on task branches (`feat/data-preprocessing`, `feat/feature-extraction`, `feat/knn`, `feat/svm`, `feat/random-forest`, `feat/cnn`, `feat/evaluation`) and merge via reviewed PR. Stop for user review before committing or pushing.

## 23. Definition of Done
A task is complete only when: relevant offline tests pass, `compileall` and `git diff --check` succeed, YAML/notebook/skill/path validations pass, no accidental binary/data files or fake results exist, and documentation reflects the actual implementation status.

## Skill Routing (Load the Relevant SKILL.md Before Working)
- Repository layout, configs, git, dependencies: `.agents/skills/project-bootstrap/SKILL.md`
- RUGD patches, manifests, splits, leakage audit: `.agents/skills/rugd-data-pipeline/SKILL.md`
- Color Histogram (HSV), LBP, HOG features: `.agents/skills/terrain-feature-engineering/SKILL.md`
- KNN, SVM, Random Forest training & tuning: `.agents/skills/traditional-ml-experiments/SKILL.md`
- Custom PyTorch CNN training & tuning: `.agents/skills/cnn-training/SKILL.md`
- Metrics, leakage checks, model comparison: `.agents/skills/model-evaluation/SKILL.md`
- Checkpoint loading, standard interface, static inference: `.agents/skills/model-inference/SKILL.md`
- Ensemble voting, calibration, weight tuning: `.agents/skills/ensemble-learning/SKILL.md`
- Realtime camera/video patch inference & FPS: `.agents/skills/realtime-inference/SKILL.md`
- NVIDIA Isaac Sim robot camera integration: `.agents/skills/isaac-sim-integration/SKILL.md`
