# Terrain Classification Project — Codex operating rules

## Mission
Build an explainable applied-machine-learning course project that classifies robot terrain patches. Core supervised models: KNN, SVM, Random Forest, and a supervised CNN. Optional K-Means is for exploratory clustering only.

## Owners
- Uông Gia Huy (Lead): architecture, CNN training/inference notebooks, integration and final review.
- Bùi Mạnh Dũng: RUGD dataset, patch labeling, Color Histogram/LBP/HOG, KNN.
- Đinh Văn Phúc: SVM, Random Forest, tuning, model comparison and error analysis.

## Safety and scientific validity
1. Never download or commit RUGD data by default. Do not commit data files, trained weights, secrets, or large experiment artifacts.
2. RUGD is semantic segmentation data. A patch label is derived from its segmentation mask; never infer its label from the RGB patch alone.
3. Split source scenes/sequences into train/validation/test *before* extracting patches to prevent leakage. Keep a stable split manifest and random seeds.
4. Fit scalers, learned transforms, oversampling and selection only on training data. Tune against validation, not test. Evaluate test once at the end.
5. For comparable metrics use the same class mapping and same held-out split across all four models. CNN receives RGB patches; traditional ML receives fixed-length features.
6. Report Accuracy, per-class Precision and Recall, Macro-F1, confusion matrix, and inference latency. Analyze mistakes and hyperparameters. Do not overstate results or assume CNN wins.
7. Work in incremental steps. For bootstrap requests create scaffolding and import-safe placeholders only; do NOT implement or train the entire pipeline prematurely.
8. Do not overwrite or force-push existing GitHub work. Inspect git status, branches, remotes and existing files first. Explain blockers rather than deleting unrelated content.

## Coding standards
- Python 3.11+, `src` package, type hints and docstrings for public functions.
- Use relative paths and config files; do not hard-code user home paths or API credentials.
- Keep independent modules in `src/preprocessing`, `src/features`, `src/models`, `src/training`, `src/inference`, `src/evaluation`. Notebooks orchestrate these modules; do not duplicate algorithm logic.
- Write small unit tests with synthetic RGB/mask inputs; avoid external dataset/network requirements in CI.
- Record configurations/seed and package versions to make experiments reproducible.

## Repository architecture and collaboration
- `src/backend/` and `frontend/` are reserved for future development and contain README only. Do not install app frameworks, create API/UI/database or restore the obsolete `src/demo/` scaffold during architecture work.
- RUGD target candidates are grass, dirt, gravel, rock and asphalt; these are provisional names, not verified dataset IDs. `configs/dataset.yaml` is the shared source for seed, paths, mapping and split; `configs/features.yaml` defines feature order. Model configs reference these shared files.
- Keep training templates in `src/training/train_<model>.ipynb`, inference templates in `src/inference/infer_<model>.ipynb`, comparison in `src/evaluation/compare_models.ipynb`, and EDA/optional K-Means in `experiments/`.
- Checkpoints: `checkpoints/<model>/model.joblib` for fitted sklearn pipelines or `model.pth` for CNN state_dict, alongside `metadata.json`. Prefer `<model>/<run_id>/` for real experiments; never silently overwrite artifacts. No fake weights or metrics.
- Metadata records model name, class names/mapping, dataset version/split identifier, patch size, feature configuration/order, preprocessing, CNN architecture when applicable, hyperparameters, seed, validation metrics, timestamp, Git SHA and relevant package versions.
- Results go to `results/metrics/<model>/<run_id>/`, `results/figures/<run_id>/` and `results/predictions/<run_id>/`. Track only small reviewed CSV/JSON, figures and non-sensitive metadata; share large artifacts outside Git with retrieval instructions.
- Inference reuses saved preprocessing and fitted transforms; never fit scalers or tune on test. Restore CNN architecture/normalization and call eval().
- Notebooks must have valid nbformat, no fabricated outputs, no hidden cell dependencies, portable project-root discovery and sequential execution. Scaffold TODO cells do not require real data/checkpoints.
- Work on task branches (feat/data-preprocessing, feat/feature-extraction, feat/knn, feat/svm, feat/random-forest, feat/cnn, feat/evaluation); changes enter main through Pull Request and lead review. Coordinate before editing a teammate's notebook. Never force push.
- For this architecture refactor, prepare the complete diff and checks, then stop for user review before any commit or push. Later Git actions require explicit authorization.

## Skill routing (load relevant SKILL.md before a task)
- Bootstrap layout, git, dependencies: `.agents/skills/project-bootstrap/SKILL.md`
- RUGD, mask and patch rules: `.agents/skills/rugd-data-pipeline/SKILL.md`
- Color Histogram, LBP and HOG: `.agents/skills/terrain-feature-engineering/SKILL.md`
- KNN/SVM/Random Forest tuning: `.agents/skills/traditional-ml-experiments/SKILL.md`
- PyTorch CNN: `.agents/skills/cnn-training/SKILL.md`
- Metrics, leakage audits, final comparison: `.agents/skills/model-evaluation/SKILL.md`
- Checkpoint loading, inference notebooks and latency: `.agents/skills/model-inference/SKILL.md`

## Definition of done
A change is done when relevant tests pass, there are no accidental binary/data files, README explains usage and assumptions, and the change stays within the assigned task.

For scaffold refactors, also validate every notebook with nbformat, parse YAML, audit gitignore (including retained metadata/figures/placeholders), and report the actual tree, tests, TODOs, status and diff. Do not claim unrun checks passed.
