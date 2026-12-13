# Terrain Classification Project — Agent Operating Rules

## 1. Project Overview
Applied Machine Learning final course project: **Robot Terrain Classification using Machine Learning, Deep Learning, and Ensemble Learning in Gazebo** (`terrain-classification`).
The project classifies 64×64 RGB terrain patches from the **RUGD Dataset** into 4 terrain classes: `grass`, `gravel`, `hard_surface` (RUGD asphalt + concrete), and `mulch` (dataset `rugd_hard_surface_v1`, canonical since 2026-12-10; the older 5-class set is legacy).

## 2. Project Objectives
1. Train and evaluate four supervised component models: **KNN**, **SVM**, **Random Forest**, and **Custom PyTorch CNN**.
2. Compare component models under a leakage-safe, comparable evaluation protocol.
3. Build **Ensemble Learning** combining component predictions (voting/weighting chosen empirically on Validation).
4. Build static patch inference and **realtime camera/video inference** pipelines.
5. Evaluate the classifiers on a simulated TurtleBot 4 in **Gazebo** (Ignition Fortress, ROS 2 Humble): semantic map from camera patches -> costmap -> stock Nav2.

## 3. Project Scope
- **In Scope:** Patch-level terrain classification (64×64 RGB patches), supervised ML/DL/Ensemble training, evaluation, realtime patch overlay inference, and the Gazebo semantic-costmap experiment using stock Nav2.
- **Out of Scope (Current Phase):** Pixel-level semantic segmentation, Isaac Sim, Reinforcement Learning, SLAM, developing new navigation or path-planning algorithms, Docker/Kubernetes/microservices/cloud servers, and expanding `src/backend/` or `frontend/` beyond README placeholders.

## 4. Team Responsibilities
- **Uông Gia Huy (Team Leader):** Architecture & progress management, Custom CNN (`src/models/cnn.py`, `src/training/train_cnn.ipynb`, `src/inference/infer_cnn.ipynb`), CNN training/validation/evaluation/tuning, Ensemble & system integration coordination.
- **Bùi Mạnh Dũng:** RUGD data preprocessing, patch extraction, data sampling, hand-crafted feature extraction (HSV, LBP, HOG), KNN (`src/models/knn.py`, `src/training/train_knn.ipynb`, `src/inference/infer_knn.ipynb`).
- **Đinh Văn Phúc:** SVM & Random Forest (`src/models/svm.py`, `src/models/random_forest.py`, corresponding train/infer notebooks), model evaluation/comparison, Gazebo simulation environment preparation.
- **Joint Coordination:** Ensemble Learning, realtime inference, and Gazebo system integration require team coordination; do not reassign detailed ownership without explicit confirmation.

## 5. Repository Architecture
- `configs/`: Configuration-driven YAML files (`dataset.yaml`, `features.yaml`, `knn.yaml`, `svm.yaml`, `random_forest.yaml`, `cnn.yaml`, `ensemble.yaml`, `inference.yaml`, `simulation.yaml`).
- `data/`: `raw/`, `processed/`, `splits/`, the canonical `rugd_hard_surface_data/` (`patches/`, `manifest.csv`, `features.npz`, `sequence_splits_new.csv`, `patch_counts.csv`), and the legacy 5-class `datasets/` tree (reference only).
- `src/`: Independent Python modules in `preprocessing/`, `features/`, `models/`, `evaluation/`, `inference/` (including `patch_predictor.py`, `realtime_predictor.py`), `simulation/` (`semantic_mapping.py` for the Gazebo experiment; the other modules are an unused Isaac Sim scaffold), notebook entrypoints in `training/`, `inference/`, `evaluation/compare_models.ipynb`, and reserved `backend/`.
- `checkpoints/<model>/<experiment_id>/`: Fitted sklearn pipelines (`<model>.joblib`, e.g. `svm.joblib`), PyTorch weights (`model.pth`), Ensemble configs, and `metadata.json`.
- `results/`: `metrics/<model>/<experiment_id>/`, `figures/<experiment_id>/`, `predictions/<experiment_id>/`.
- `experiments/sim_tb4_semantic_nav/` (Gazebo + Nav2, three scenarios), `experiments/sim_tb4_terrain_gate/` (shared Gazebo launch/lighting), `reports/`, `tests/`, `frontend/` (reserved README only).

## 6. Dataset Conventions
- Canonical dataset `rugd_hard_surface_v1` lives at `data/rugd_hard_surface_data/` (not in Git): 173,180 64×64 RGB patches, purity ≥ 0.80, 18 sequences, split `rugd_seq_split_v2`, seed 42. Classes: `grass`, `gravel`, `hard_surface` (from RUGD `asphalt` + `concrete`; `original_label` column keeps the source), `mulch`.
- `manifest.csv` columns: `patch_path, split, sequence, frame, x, y, size, label, purity, original_label`; `patch_path` is relative to the dataset root.
- **Never** re-download RUGD, re-run patch extraction, delete/overwrite/mass-copy patches, change patch labels/sizes, or create duplicate physical image directories per model.
- The old 5-class set (`asphalt, dirt, grass, gravel, rock` under `data/datasets/`) is legacy; never mix its metrics with the 4-class set.

## 7. Traditional ML Data Pipeline
- KNN, SVM, and Random Forest use `data/rugd_hard_surface_data/features.npz` (arrays `X` 173,180 × 1,822 raw unscaled float32 = 48 HSV + 10 LBP + 1,764 HOG, `labels`, `original_labels`, `split`, `feature_names`), rows in `manifest.csv` order; load via `src/training/feature_table.py` (`load_variant`), selected by `data_variant` in each model config.
- Values were verified identical to `src/features/FeatureExtractor` on sampled patches. **Do NOT** re-run feature extraction or modify stored feature values.
- Fit `StandardScaler` (KNN/SVM), feature selection, or resampling strictly on Train inside a `sklearn.pipeline.Pipeline`.

## 8. CNN Data Pipeline
- Custom PyTorch CNN receives 64×64 RGB patches directly (never hand-crafted HSV/LBP/HOG vectors).
- The Full variant reads `data/rugd_hard_surface_data/manifest.csv`.
- **Always** use the manifest `split` column (`train`, `val`, `test`) as the source of truth—**never** use `ImageFolder` or `random_split`.
- Apply augmentation strictly on `train`; do not use pretrained models as the default baseline.

## 9. Dataset Variants
- **CNN Full:** `data/rugd_hard_surface_data/manifest.csv`.
- **CNN Reduced:** not generated yet for `rugd_hard_surface_v1` (`cnn_variants.reduced.manifest: null`), so EXP02–EXP04 cannot run until a train-only undersampled manifest with identical Validation/Test is provided.

## 10. Class Mapping Conventions
- Canonical shared mapping in `configs/dataset.yaml`: `grass: 0`, `gravel: 1`, `hard_surface: 2`, `mulch: 3`.
- **Never** assume sklearn and PyTorch internal class indices match; always store `class_names` and `class_to_index` in `metadata.json` and align predictions/probabilities by class name during evaluation and Ensemble aggregation.

## 11. Data Leakage Prevention
- Split source sequences into `train`/`val`/`test` *before* patch extraction; keep every sequence and frame in exactly one split.
- **Audit Status (`rugd_hard_surface_v1`, 2026-12-10):** 0 sequences and 0 `(sequence, frame)` pairs in more than one split; 0 duplicate `patch_path`; manifest split matches `sequence_splits_new.csv`; physical folder split in `patch_path` agrees with the `split` column on every row; `features.npz` rows align 1:1 with `manifest.csv` (labels and splits). Split sizes: Train 102,431 / Val 32,940 / Test 37,809.
- Always use the logical `split` column as source of truth. The 2026-12-03 audits in `reports/` describe the legacy 5-class set.

## 12. Notebook-First Training Policy
- All model training and tuning MUST run sequentially in local Jupyter Notebooks (`src/training/train_{knn,svm,random_forest,cnn,ensemble}.ipynb`).
- **Do NOT** create `train_knn.py`, `train_svm.py`, `train_random_forest.py`, or `train_cnn.py` to replace notebooks.
- Notebooks orchestrate reusable modules in `src/`; provide Vietnamese Markdown explanations with English code identifiers. No Google Colab dependency; prefer local Python (`ML-terrain`) + CUDA GPU when available.

## 13. Model Checkpoint Conventions
- Store runs under `checkpoints/<model>/<experiment_id>/` using exclusive directory creation (`exist_ok=False`), containing `<model>.joblib` (sklearn pipeline) or `model.pth` (PyTorch `state_dict`) or `ensemble_config.json`, plus `metadata.json`.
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

## 18. Gazebo Simulation Conventions
- Gazebo is the only simulator in use: Ignition Fortress + ROS 2 Humble + TurtleBot 4, under `experiments/sim_tb4_semantic_nav/` (read its `README.md` first).
- Keep ROS 2/Gazebo on the system Python, isolated from `ML-terrain`; keep `src/simulation/semantic_mapping.py` simulator-independent. Never auto-install simulators or auto-download robot assets.
- All models in one scenario share the same images, planner, and controller. Compare models only within a scenario, never fill unseen cells from ground truth, and record models without a 4-class checkpoint as skipped.

## 19. Coding Standards
- Python 3.11+, `src` package, type hints and docstrings for public classes/functions, relative paths via `pathlib` and `configs/*.yaml` (no hard-coded home/Colab paths or secrets).
- Keep scaffold modules import-safe with zero side effects on import.

## 20. Testing Requirements
- Write offline unit/smoke tests with synthetic RGB/mask/feature data (no external dataset, network, or Gazebo required in CI).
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
- Gazebo + Nav2 experiment: `experiments/sim_tb4_semantic_nav/README.md`
- Isaac Sim (legacy, not in use; do not follow for new work): `.agents/skills/isaac-sim-integration/SKILL.md`
