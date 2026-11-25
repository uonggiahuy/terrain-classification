---
name: project-bootstrap
description: Scaffold and safely publish the terrain-classification Python repository with conventional directories, empty placeholders, documentation, and Git checks. Use for initial repository setup or structure changes.
---

# Project bootstrap

Use when setting up the project structure, dependencies, packaging, repository instructions or first push.

1. Inspect current repository state: `git status`, `git remote -v`, `git branch -a`, `git log -1` (if available), and existing files. Never overwrite unrelated work.
2. Create exactly the requested base paths: `data/raw`, `data/processed`, `data/splits`, `src/preprocessing`, `src/features`, `src/models`, `src/evaluation`, `src/demo`, `experiments`, `configs`, `results`, `reports`, `requirements.txt`, `README.md`.
3. Git ignores empty directories: create `.gitkeep` in empty directories and add appropriate `__init__.py` for Python packages.
4. Create skeletal `src/models/knn.py`, `svm.py`, `random_forest.py`, `cnn.py` with import-safe TODO/docstrings; do not invent trained accuracy or full implementations.
5. Provide `.gitignore` for data images/masks, model binaries, checkpoint logs, virtual environments, secrets, caches and large outputs, while retaining `.gitkeep` files, configs and small docs.
6. Add `AGENTS.md`, local skills and concise README containing setup, dataset link, pipeline, owners, and development expectations. Use minimal sensible dependencies or split optional requirements by model type; do not install huge packages unless asked.
7. Add synthetic offline smoke tests for imports and folder layout. Run `python -m compileall src`, relevant tests, and `git status --short`.
8. If remote has an existing history, fetch and integrate safely first. Use normal push, never `--force`; honor permissions/branch protection. For a pristine remote initialize `main` with a descriptive first commit.
9. State verified commit SHA, pushed branch, remote URL and test results; if push fails, state exactly why and leave a usable local tree.

Explicitly leave real dataset download, feature implementation and model training for subsequent assigned tasks.
