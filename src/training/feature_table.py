"""Load the precomputed HSV + LBP + HOG feature table for the classical models.

The CSV has one row per patch: metadata columns (``patch_path``, ``split``,
``sequence``, ``frame``, ``x``, ``y``, ``size``, ``label``, ``purity``) followed by
feature columns in a fixed order. Labels come from the segmentation masks during
patch extraction; nothing here infers labels from RGB.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

META_COLUMNS = ("patch_path", "split", "sequence", "frame", "x", "y", "size", "label", "purity")
SPLITS = ("train", "val", "test")


@dataclass
class FeatureTable:
    """Feature matrix with per-row label, split and source sequence."""

    X: np.ndarray
    y: np.ndarray
    split: np.ndarray
    sequence: np.ndarray
    feature_names: list[str]

    def subset(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(X, y)`` for one split name: train, val or test."""
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
        mask = self.split == split
        return self.X[mask], self.y[mask]


def load_feature_table(
    csv_path: str | Path, cache_path: str | Path | None = None, chunksize: int = 5000
) -> FeatureTable:
    """Read the feature CSV as float32, optionally caching a ``.npz`` copy.

    The cache is only a faster copy of the same CSV; it is rebuilt when the CSV is
    newer. Keep the cache under a git-ignored folder such as ``data/processed``.
    """
    csv_path = Path(csv_path)
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.is_file() and cache_path.stat().st_mtime >= csv_path.stat().st_mtime:
            with np.load(cache_path, allow_pickle=False) as data:
                return FeatureTable(
                    X=data["X"], y=data["y"], split=data["split"],
                    sequence=data["sequence"], feature_names=data["feature_names"].tolist(),
                )

    import pandas as pd

    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    missing = [c for c in ("split", "sequence", "label") if c not in header]
    if missing:
        raise ValueError(f"Feature CSV lacks required columns: {missing}")
    feature_names = [c for c in header if c not in META_COLUMNS]
    dtypes = {name: np.float32 for name in feature_names}
    dtypes.update({"split": str, "sequence": str, "label": str})
    # Read in chunks into one preallocated float32 array: a single read of a
    # multi-GB CSV with ~1800 columns needs several times its size in RAM.
    with csv_path.open("rb") as handle:
        n_rows = sum(1 for _ in handle) - 1
    X = np.empty((n_rows, len(feature_names)), dtype=np.float32)
    labels, splits, sequences = [], [], []
    row = 0
    reader = pd.read_csv(
        csv_path, usecols=["split", "sequence", "label", *feature_names],
        dtype=dtypes, chunksize=chunksize,
    )
    for chunk in reader:
        end = row + len(chunk)
        X[row:end] = chunk[feature_names].to_numpy(np.float32)
        labels.append(chunk["label"].to_numpy(str))
        splits.append(chunk["split"].to_numpy(str))
        sequences.append(chunk["sequence"].to_numpy(str))
        row = end
    table = FeatureTable(
        X=X[:row],
        y=np.concatenate(labels),
        split=np.concatenate(splits),
        sequence=np.concatenate(sequences),
        feature_names=feature_names,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path, X=table.X, y=table.y, split=table.split,
            sequence=table.sequence, feature_names=np.array(feature_names),
        )
    return table


def load_feature_npz(npz_path: str | Path, manifest_path: str | Path) -> FeatureTable:
    """Load a precomputed ``features.npz`` and take each row's sequence from the manifest.

    The archive must hold ``X``, ``labels``, ``split`` and ``feature_names`` with rows
    in manifest order. Labels and splits are cross-checked against the manifest so a
    stale or reordered archive fails loudly instead of silently mislabelling rows.
    """
    import pandas as pd

    manifest = pd.read_csv(manifest_path, usecols=["split", "sequence", "label"], dtype=str)
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [k for k in ("X", "labels", "split", "feature_names") if k not in data.files]
        if missing:
            raise ValueError(f"{npz_path} lacks arrays: {missing}")
        X = np.ascontiguousarray(data["X"], dtype=np.float32)
        y = data["labels"].astype(str)
        split = data["split"].astype(str)
        names = data["feature_names"].astype(str).tolist()
    if len(manifest) != len(y):
        raise ValueError(f"Row count differs: npz {len(y)} vs manifest {len(manifest)}.")
    if not (np.array_equal(y, manifest["label"].to_numpy(str))
            and np.array_equal(split, manifest["split"].to_numpy(str))):
        raise ValueError("npz labels/splits do not match the manifest row order.")
    if X.shape != (len(y), len(names)):
        raise ValueError(f"X shape {X.shape} does not match {len(y)} rows x {len(names)} features.")
    return FeatureTable(X=X, y=y, split=split, sequence=manifest["sequence"].to_numpy(str),
                        feature_names=names)


def load_variant(root: str | Path, variant: dict, cache_path: str | Path | None = None) -> FeatureTable:
    """Load one ``dataset.yaml:traditional_ml_variants`` entry (``npz`` or ``csv``)."""
    root = Path(root)
    if variant["format"] == "npz":
        return load_feature_npz(root / variant["features_npz"], root / variant["manifest"])
    if variant["format"] == "csv":
        return load_feature_table(root / variant["features_csv"], cache_path)
    raise ValueError(f"Unknown variant format {variant['format']!r}")


def variant_source(root: str | Path, variant: dict) -> Path:
    """Return the main feature file of a variant, used to check that data is present."""
    key = "features_npz" if variant["format"] == "npz" else "features_csv"
    return Path(root) / variant[key]


def audit_sequence_overlap(table: FeatureTable) -> dict[str, list[str]]:
    """Return sequences that appear in more than one split (should be empty)."""
    owners: dict[str, set[str]] = {}
    for seq, split in zip(table.sequence, table.split):
        owners.setdefault(str(seq), set()).add(str(split))
    return {seq: sorted(splits) for seq, splits in owners.items() if len(splits) > 1}


def stratified_subsample(
    X: np.ndarray, y: np.ndarray, max_samples: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a class-stratified subsample of at most ``max_samples`` rows.

    Every class keeps at least one row so rare classes are not dropped. Used only
    to make hyperparameter search affordable on the training split.
    """
    if max_samples is None or len(y) <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    fraction = max_samples / len(y)
    chosen = []
    for cls, count in zip(classes, counts):
        idx = np.flatnonzero(y == cls)
        take = max(1, int(round(count * fraction)))
        chosen.append(rng.choice(idx, size=min(take, count), replace=False))
    order = np.sort(np.concatenate(chosen))
    return X[order], y[order]
