---
name: project-bootstrap
description: Scaffold and safely refactor the terrain-classification Python repository with conventional directories, configuration contracts, documentation, and Git checks. Use for repository structure, config, or dependency updates.
---

# Project Bootstrap & Architecture Refactoring

Use when initializing or restructuring the repository, configuration files, skills, or documentation.

1. Inspect repository state first (`git status`, `git branch -a`, `git remote -v`, `git log -n 5`, and existing files). Never overwrite teammate notebooks, datasets, or uncommitted work, and never run `git reset --hard`, `git clean`, or force push.
2. Maintain the unified modular repository structure:
   - `configs/`: 9 YAML configurations (`dataset`, `features`, `knn`, `svm`, `random_forest`, `cnn`, `ensemble`, `inference`, `simulation`).
   - `src/preprocessing/`, `src/features/`, `src/models/` (`knn.py`, `svm.py`, `random_forest.py`, `cnn.py`, `ensemble.py`), `src/training/` (notebook-first `train_<model>.ipynb`, no `train_*.py` replacements), `src/evaluation/` (`metrics.py`, `visualization.py`, `compare_models.ipynb`), `src/inference/` (`model_loader.py`, `predictor.py`, `patch_predictor.py`, `realtime_predictor.py`, `infer_<model>.ipynb`), `src/simulation/` (Isaac Sim scaffold), `src/backend/` & `frontend/` (README-only reserved directories).
   - `checkpoints/<model>/<experiment_id>/`, `results/{metrics,figures,predictions}/`, `experiments/`, `reports/`, `tests/`.
3. Keep empty tracked directories via `.gitkeep`, Python packages with `__init__.py`, and import-safe scaffold modules (no heavy runtime imports or side effects on import).
4. Keep `.gitignore` blocking large datasets, images, arrays, binaries, checkpoints, video, and USD simulation assets while retaining `.gitkeep`, YAML configs, `reports/*.md`, small CSV/JSON summaries, `checkpoints/**/metadata.json`, and `results/figures/**/*.png`.
5. Keep environments modular: training/ML dependencies stay in `ML-terrain` (`requirements.txt`); NVIDIA Isaac Sim dependencies must remain isolated in a separate simulation environment if incompatible.
6. Keep `AGENTS.md` (routing to all 10 skills in `.agents/skills/`), `README.md` (Vietnamese overview, roadmap, status), and offline smoke/template tests synchronized.
7. Validate Python compilation (`compileall`), YAML schemas, notebook format/sequential execution, path resolution, `git diff --check`, and `git status` before stopping for review. Never commit or push automatically.
