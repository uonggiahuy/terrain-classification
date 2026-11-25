---
name: project-bootstrap
description: Scaffold and safely refactor the terrain-classification Python repository with conventional directories, empty placeholders, documentation, and Git checks. Use for initial repository setup or structure changes.
---

# Project bootstrap

Use when setting up the project structure, dependencies, packaging, repository instructions or first push.

1. Inspect current repository state: `git status`, `git remote -v`, `git branch -a`, `git log -1` (if available), and existing files. Never overwrite unrelated work.
2. Preserve existing implementations; follow the current README architecture. Base paths include: `data/raw`, `data/processed`, `data/splits`, `src/preprocessing`, `src/features`, `src/models`, `src/evaluation`, `src/training`, `src/inference`, `src/backend` (README only), `frontend` (README only), `checkpoints/<model>`, `experiments`, `configs`, `results`, `reports`, `requirements.txt`, `README.md`.
3. Git ignores empty directories: create `.gitkeep` in empty directories and add appropriate `__init__.py` for Python packages.
4. Create skeletal `src/models/knn.py`, `svm.py`, `random_forest.py`, `cnn.py` with import-safe TODO/docstrings; do not invent trained accuracy or full implementations.
5. Provide `.gitignore` for data images/masks, model binaries, checkpoint logs, virtual environments, secrets, caches and large outputs, while retaining `.gitkeep` files, configs and small docs.
6. Update `AGENTS.md`, the seven local skills and Vietnamese onboarding README containing setup, dataset link, pipeline, owners, and development expectations. Use minimal sensible dependencies or split optional requirements by model type; do not install huge packages unless asked.
7. Keep algorithm placeholders import-safe. Create valid empty-output training/inference notebooks and six YAML configs per README. Validate nbformat, YAML, portable paths/imports, sequential scaffold cell execution and gitignore. Run `python -m compileall src`, offline smoke tests and `git status --short`. No data/checkpoints needed.
8. Inspect src/demo before retiring it; preserve real logic and reuse/move existing functionality rather than duplicating it. Keep placeholders in otherwise empty checkpoint/result folders; ignore binaries but allow safe metadata and small result figures.
9. Report created/changed/moved/retired files, actual tree, verification, TODOs and diff/status. Stop before commit/push when review is requested. Future changes go through task branch and reviewed PR; never force push. Fetch/integrate remote changes safely before any authorized publication.

Explicitly leave real dataset download, feature implementation and model training for subsequent assigned tasks.
