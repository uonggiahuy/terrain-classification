"""Random Forest terrain classifier on the 1,822-dim HSV/LBP/HOG features (owner: Phúc).

One pipeline, trained on the full train split::

    raw features -> RandomForestClassifier (bagged CART trees, Gini) -> class probabilities

Trees split on thresholds, so feature scaling is unnecessary. The model is still
wrapped in a ``Pipeline`` so every classical model is saved and loaded the same way.
``predict_proba`` (mean of leaf class frequencies over trees) is native, so the model
can join Soft Voting without calibration.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def build_random_forest_pipeline(
    n_estimators: int = 300,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    min_samples_split: int = 2,
    max_features: str | float = "sqrt",
    class_weight: str | None = "balanced",
    seed: int = 42,
    n_jobs: int = 4,
) -> Pipeline:
    """Build an unfitted Random Forest pipeline.

    Args:
        n_estimators: Number of trees voting on each prediction.
        max_depth: Depth limit; ``None`` grows trees until leaves are pure.
        min_samples_leaf: Minimum (unweighted) samples per leaf; larger = smoother,
            more regularised trees and better-calibrated probabilities.
        min_samples_split: Minimum samples required to split an internal node.
        max_features: Features considered per split; controls tree diversity.
        class_weight: ``"balanced"`` reweights classes by inverse frequency.
        seed: Random state for bootstrap sampling and feature selection.
        n_jobs: Parallel tree-building workers (``-1`` = all cores; default 4 keeps a
            laptop cool).
    """
    forest = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split, max_features=max_features,
        class_weight=class_weight, random_state=seed, n_jobs=n_jobs,
    )
    return Pipeline([("forest", forest)])


def expand_random_forest_grid(search: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand the YAML search space into a list of parameter dicts."""
    keys = list(search)
    return [dict(zip(keys, values)) for values in product(*(search[k] for k in keys))]


def feature_importance_by_group(
    pipeline: Pipeline, feature_names: list[str]
) -> dict[str, float]:
    """Sum impurity importances per descriptor prefix (``hsv``, ``lbp``, ``hog``).

    Impurity importance is biased toward many correlated features (e.g. HOG bins),
    so treat it as a rough indication, not a causal ranking.
    """
    importances = pipeline.named_steps["forest"].feature_importances_
    groups: dict[str, float] = {}
    for name, value in zip(feature_names, importances):
        prefix = name.split("_", 1)[0]
        groups[prefix] = groups.get(prefix, 0.0) + float(value)
    return dict(sorted(groups.items(), key=lambda item: -item[1]))


def top_features(pipeline: Pipeline, feature_names: list[str], k: int = 20) -> list[tuple[str, float]]:
    """Return the ``k`` individual features with the highest impurity importance."""
    importances = pipeline.named_steps["forest"].feature_importances_
    order = np.argsort(importances)[::-1][:k]
    return [(feature_names[i], float(importances[i])) for i in order]
