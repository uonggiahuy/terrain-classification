"""Grid search on a validation split and leakage-safe artifact saving for sklearn models."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import classification_metrics


def run_grid_search(
    build: Callable[..., Pipeline],
    grid: list[dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_names: Sequence[str],
    fixed_params: dict[str, Any] | None = None,
    verbose: bool = True,
    progress_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Fit each configuration on train and score it on validation only.

    Returns one row per configuration with fit/predict time, train and validation
    Accuracy and Macro-F1. Test data must never be passed here.

    If ``progress_path`` is given, every finished row is appended to that JSON file
    and configurations already recorded there are reused instead of refitted, so an
    interrupted search resumes where it stopped.
    """
    saved: list[dict[str, Any]] = []
    if progress_path is not None and Path(progress_path).is_file():
        saved = json.loads(Path(progress_path).read_text(encoding="utf-8"))
    rows = []
    for index, params in enumerate(grid, start=1):
        previous = next((r for r in saved if all(r.get(k) == v for k, v in params.items())
                         and set(params) <= set(r)), None)
        if previous is not None:
            rows.append(previous)
            if verbose:
                print(f"[{index}/{len(grid)}] {params} -> val Macro-F1 {previous['val_macro_f1']:.4f} (đã có, bỏ qua)")
            continue
        pipeline = build(**params, **(fixed_params or {}))
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        val_pred = pipeline.predict(X_val)
        predict_seconds = time.perf_counter() - start
        train_scores = classification_metrics(y_train, pipeline.predict(X_train), class_names)
        val_scores = classification_metrics(y_val, val_pred, class_names)
        row = {
            **params,
            "train_accuracy": train_scores["accuracy"],
            "train_macro_f1": train_scores["macro_f1"],
            "val_accuracy": val_scores["accuracy"],
            "val_macro_f1": val_scores["macro_f1"],
            "fit_seconds": fit_seconds,
            "val_predict_seconds": predict_seconds,
        }
        rows.append(row)
        if progress_path is not None:
            saved.append(row)
            Path(progress_path).parent.mkdir(parents=True, exist_ok=True)
            Path(progress_path).write_text(json.dumps(saved, indent=1, default=_json_default), encoding="utf-8")
        if verbose:
            print(f"[{index}/{len(grid)}] {params} -> val Macro-F1 {row['val_macro_f1']:.4f} "
                  f"(train {row['train_macro_f1']:.4f}, fit {fit_seconds:.1f}s)")
    return rows


def best_row(rows: list[dict[str, Any]], metric: str = "val_macro_f1") -> dict[str, Any]:
    """Pick the configuration with the highest validation metric (ties: faster fit)."""
    return max(rows, key=lambda r: (r[metric], -r["fit_seconds"]))


def new_run_id(model: str) -> str:
    """Create a timestamped run ID such as ``svm_20261209-153000``."""
    return f"{model}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def git_sha(root: Path) -> str | None:
    """Return the current commit SHA, or ``None`` outside a git checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions(names: Sequence[str] = ("numpy", "scikit-learn", "pandas", "joblib")) -> dict[str, str]:
    """Return installed versions of the given packages plus Python."""
    versions = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def save_sklearn_run(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    checkpoint_dir: Path,
    metrics_dir: Path,
    tables: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[Path, Path]:
    """Save ``<model>.joblib`` (named by ``metadata["model"]``) + ``metadata.json`` and metric summaries for one run.

    Both run folders are created with ``exist_ok=False`` so an existing run is never
    overwritten. Returns ``(checkpoint_dir, metrics_dir)``.
    """
    import csv

    import joblib

    model_filename = f"{metadata['model']}.joblib"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    metrics_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(pipeline, checkpoint_dir / model_filename)
    text = json.dumps(metadata, indent=2, ensure_ascii=False, default=_json_default)
    (checkpoint_dir / "metadata.json").write_text(text, encoding="utf-8")
    (metrics_dir / "metadata.json").write_text(text, encoding="utf-8")
    for name, rows in (tables or {}).items():
        if not rows:
            continue
        with (metrics_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            fieldnames = list(dict.fromkeys(key for row in rows for key in row))  # union, first-seen order
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return checkpoint_dir, metrics_dir


def save_predictions(
    path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    score_classes: Sequence[str],
    extra_columns: dict[str, np.ndarray] | None = None,
) -> Path:
    """Write per-patch predictions (and per-class scores, named by class) to CSV.

    Score columns are labelled ``score_<class>`` using ``score_classes`` (the model's
    own ``classes_`` order) so the Ensemble can align them by class name.
    """
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    frame = pd.DataFrame(extra_columns or {})
    frame["true_label"] = y_true
    frame["predicted_label"] = y_pred
    for index, name in enumerate(score_classes):
        frame[f"score_{name}"] = np.asarray(scores)[:, index]
    frame.to_csv(path, index=False)
    return path


def timestamp_utc() -> str:
    """ISO-8601 UTC timestamp for metadata."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Not JSON serialisable: {type(value)!r}")
