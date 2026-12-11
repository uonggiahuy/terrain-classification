"""Classification metrics and inference latency shared by all models (owner: Phúc).

Class order is always passed explicitly so confusion matrices and per-class rows
line up across KNN, SVM, Random Forest and CNN. Zero division yields 0.0.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def classification_metrics(
    y_true: Sequence[Any], y_pred: Sequence[Any], class_names: Sequence[str]
) -> dict[str, Any]:
    """Compute Accuracy, Balanced Accuracy, Macro/Weighted-F1, per-class Precision/Recall/F1 and confusion matrix.

    Returns a JSON-serialisable dict. Confusion matrix rows are true classes and
    columns are predicted classes, both in ``class_names`` order.
    """
    labels = list(class_names)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    present = support > 0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()) if support.sum() else 0.0,
        "macro_f1_present_classes": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {
            name: {
                "precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)
            }
            for name, p, r, f, s in zip(labels, precision, recall, f1, support)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_names": labels,
    }


def measure_latency(
    predict: Callable[[np.ndarray], Any],
    X: np.ndarray,
    batch_size: int = 256,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, float]:
    """Time ``predict`` on batches of ``X`` and report milliseconds per sample.

    Warmup batches are excluded. Report hardware and batch size alongside the result.
    """
    batch = X[:batch_size]
    if len(batch) == 0:
        raise ValueError("Need at least one sample to time inference.")
    for _ in range(warmup):
        predict(batch)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(batch)
        timings.append(time.perf_counter() - start)
    per_sample_ms = np.array(timings) * 1000.0 / len(batch)
    return {
        "batch_size": int(len(batch)),
        "repeats": int(repeats),
        "ms_per_sample_mean": float(per_sample_ms.mean()),
        "ms_per_sample_std": float(per_sample_ms.std()),
    }
