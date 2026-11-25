# Terrain Classification Project — Codex operating rules

## Mission
Build an explainable applied-machine-learning course project that classifies robot terrain patches. Core supervised models: KNN, SVM, Random Forest, and a supervised CNN. Optional K-Means is for exploratory clustering only.

## Owners
- Uông Gia Huy (Lead): architecture, CNN, integration, demo, final review.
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
- Keep independent modules in `src/preprocessing`, `src/features`, `src/models`, `src/evaluation`, `src/demo`.
- Write small unit tests with synthetic RGB/mask inputs; avoid external dataset/network requirements in CI.
- Record configurations/seed and package versions to make experiments reproducible.

## Skill routing (load relevant SKILL.md before a task)
- Bootstrap layout, git, dependencies: `.agents/skills/project-bootstrap/SKILL.md`
- RUGD, mask and patch rules: `.agents/skills/rugd-data-pipeline/SKILL.md`
- Color Histogram, LBP and HOG: `.agents/skills/terrain-feature-engineering/SKILL.md`
- KNN/SVM/Random Forest tuning: `.agents/skills/traditional-ml-experiments/SKILL.md`
- PyTorch CNN: `.agents/skills/cnn-training/SKILL.md`
- Metrics, leakage audits, final comparison: `.agents/skills/model-evaluation/SKILL.md`

## Definition of done
A change is done when relevant tests pass, there are no accidental binary/data files, README explains usage and assumptions, and the change stays within the assigned task.
