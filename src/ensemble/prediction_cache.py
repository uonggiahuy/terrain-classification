"""Sample-aligned Prediction Cache and sequence-aware Validation sub-splitting.

Ensures CNN, KNN, SVM, and Random Forest outputs are stored against exact
`patch_path`, `sequence`, `frame`, and `y_true` identities with zero duplicate or
missing samples, and builds leakage-aware Validation subsets without touching Test.

Import-safe: no datasets or checkpoints loaded on import.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .calibration import stable_softmax
from .model_adapters import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASS_TO_INDEX,
    HandcraftedFeatureExtractorAdapter,
    validate_probabilities,
)


def _natural_frame_sort_key(frame_value: str) -> tuple[Any, ...]:
    """Sort frame identifiers naturally (e.g. 'frame_9' < 'frame_10')."""
    parts = re.split(r"(\d+)", str(frame_value))
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _load_and_verify_precomputed_features(
    manifest_df: pd.DataFrame,
    subset_indices: np.ndarray,
    dataset_root: Path,
    features_npz_path: Path,
    verify_samples: int = 5,
    extractor: HandcraftedFeatureExtractorAdapter | None = None,
) -> np.ndarray:
    """Slice precomputed `features.npz` matching manifest rows after strict integrity checks."""
    with np.load(features_npz_path, allow_pickle=True) as npz:
        X_all = npz["X"]
        labels_all = np.asarray(npz["labels"], dtype=str)
        splits_all = np.asarray(npz["split"], dtype=str)
        npz_names = [str(n) for n in npz["feature_names"]]

    if len(X_all) != len(manifest_df):
        raise ValueError(
            f"features.npz row count ({len(X_all)}) != manifest.csv row count ({len(manifest_df)})"
        )
    if not np.array_equal(labels_all, manifest_df["label"].to_numpy(dtype=str)):
        raise ValueError("features.npz labels do not match manifest.csv label column order.")
    if not np.array_equal(splits_all, manifest_df["split"].to_numpy(dtype=str)):
        raise ValueError("features.npz splits do not match manifest.csv split column order.")

    ext = extractor or HandcraftedFeatureExtractorAdapter()
    if npz_names != ext.get_feature_names():
        raise ValueError("features.npz feature_names order does not match FeatureExtractor.")

    if verify_samples > 0 and len(subset_indices) > 0:
        step = max(1, len(subset_indices) // min(verify_samples, len(subset_indices)))
        check_idx = subset_indices[::step][:verify_samples]
        for idx in check_idx:
            rel_path = str(manifest_df.iloc[int(idx)]["patch_path"])
            live_vec = ext.extractor.extract_from_path(dataset_root / rel_path)
            cached_vec = np.asarray(X_all[int(idx)], dtype=np.float32)
            diff = float(np.max(np.abs(live_vec - cached_vec)))
            if diff > 1e-4:
                raise ValueError(
                    f"Precomputed feature mismatch at row {idx} ({rel_path}): max_abs_diff={diff:.6e}"
                )

    return np.asarray(X_all[subset_indices], dtype=np.float32)


def validate_prediction_cache(
    cache: Mapping[str, Any],
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
) -> dict[str, Any]:
    """Verify Prediction Cache completeness, uniqueness, finite values, and class alignment."""
    required = (
        "patch_path",
        "sequence",
        "frame",
        "split",
        "y_true",
        "cnn_logits",
        "cnn_probs",
        "knn_probs",
        "svm_margins",
        "svm_probs_uncalibrated",
        "rf_probs",
    )
    missing = [k for k in required if k not in cache]
    if missing:
        raise ValueError(f"Prediction cache missing required fields: {missing}")

    patch_paths = np.asarray(cache["patch_path"], dtype=str)
    n = len(patch_paths)
    if n == 0:
        raise ValueError("Prediction cache is empty.")
    if len(set(patch_paths.tolist())) != n:
        raise ValueError("Prediction cache contains duplicate patch_path IDs.")

    y_true = np.asarray(cache["y_true"], dtype=np.int64)
    if y_true.shape != (n,):
        raise ValueError(f"Expected y_true shape ({n},), got {y_true.shape}")
    num_classes = len(class_names)
    if (y_true < 0).any() or (y_true >= num_classes).any():
        raise ValueError("y_true contains out-of-range class indices.")

    cnn_logits = np.asarray(cache["cnn_logits"], dtype=np.float64)
    svm_margins = np.asarray(cache["svm_margins"], dtype=np.float64)
    if cnn_logits.shape != (n, num_classes) or not np.isfinite(cnn_logits).all():
        raise ValueError("Invalid or non-finite cnn_logits in prediction cache.")
    if svm_margins.shape != (n, num_classes) or not np.isfinite(svm_margins).all():
        raise ValueError("Invalid or non-finite svm_margins in prediction cache.")

    for prob_key in ("cnn_probs", "knn_probs", "svm_probs_uncalibrated", "rf_probs"):
        arr = validate_probabilities(cache[prob_key], num_classes=num_classes)
        if arr.shape[0] != n:
            raise ValueError(f"{prob_key} row count mismatch: {arr.shape[0]} != {n}")

    return {
        "n_samples": int(n),
        "splits": sorted(set(np.asarray(cache["split"], dtype=str).tolist())),
        "sequences": sorted(set(np.asarray(cache["sequence"], dtype=str).tolist())),
        "class_counts": {
            str(class_names[i]): int(np.sum(y_true == i)) for i in range(num_classes)
        },
    }


def generate_prediction_cache(
    adapters: Mapping[str, Any],
    manifest_path: str | Path,
    dataset_root: str | Path,
    output_path: str | Path,
    split: str = "val",
    features_npz_path: str | Path | None = None,
    use_precomputed_features: bool = True,
    verify_feature_samples: int = 5,
    batch_size: int = 256,
    max_samples: int | None = None,
    stratified_subset: bool = True,
    seed: int = 42,
    class_to_index: Mapping[str, int] = CANONICAL_CLASS_TO_INDEX,
) -> dict[str, Any]:
    """Run all 4 base models on the same aligned split rows and save NPZ + JSON cache."""
    root = Path(dataset_root).resolve()
    df_all = pd.read_csv(manifest_path, keep_default_na=False)
    split_mask = (df_all["split"] == split).to_numpy()
    split_indices = np.flatnonzero(split_mask)
    if len(split_indices) == 0:
        raise ValueError(f"No rows found for split={split!r} in {manifest_path}")

    if max_samples is not None and max_samples < len(split_indices):
        rng = np.random.default_rng(seed)
        if stratified_subset:
            sub_df = df_all.iloc[split_indices]
            chosen: list[int] = []
            # Proportional allocation by (sequence, label) with min 1 per non-empty group.
            groups = list(sub_df.groupby(["sequence", "label"], sort=True))
            quotas = np.maximum(
                1,
                np.round(np.array([len(g) for _, g in groups]) / len(sub_df) * max_samples).astype(int),
            )
            for ( _, grp), quota in zip(groups, quotas):
                idx_pool = grp.index.to_numpy()
                take = min(int(quota), len(idx_pool))
                chosen.extend(rng.choice(idx_pool, size=take, replace=False).tolist())
            chosen_arr = np.sort(np.asarray(chosen[:max_samples], dtype=np.int64))
            split_indices = chosen_arr
        else:
            split_indices = np.sort(rng.choice(split_indices, size=int(max_samples), replace=False))

    sub_df = df_all.iloc[split_indices].reset_index(drop=True)
    patch_rel_paths = sub_df["patch_path"].to_numpy(dtype=str)
    patch_full_paths = [root / rel for rel in patch_rel_paths]
    sequences = sub_df["sequence"].to_numpy(dtype=str)
    frames = sub_df["frame"].to_numpy(dtype=str)
    splits = sub_df["split"].to_numpy(dtype=str)
    y_true = np.array([int(class_to_index[lbl]) for lbl in sub_df["label"]], dtype=np.int64)

    # Feature vectors for KNN / SVM / RF
    extractor = adapters.get("feature_extractor")
    if use_precomputed_features and features_npz_path is not None and Path(features_npz_path).is_file():
        X_feat = _load_and_verify_precomputed_features(
            manifest_df=df_all,
            subset_indices=split_indices,
            dataset_root=root,
            features_npz_path=Path(features_npz_path),
            verify_samples=verify_feature_samples,
            extractor=extractor,
        )
    else:
        ext = extractor or HandcraftedFeatureExtractorAdapter()
        X_feat = ext.extract_batch(patch_full_paths)

    cnn_adapter = adapters["cnn"]
    knn_adapter = adapters["knn"]
    svm_adapter = adapters["svm"]
    rf_adapter = adapters["rf"]

    cnn_logits = cnn_adapter.predict_logits(patch_full_paths, batch_size=batch_size).astype(np.float32)
    cnn_probs = stable_softmax(cnn_logits).astype(np.float32)
    knn_probs = knn_adapter.predict_proba_from_features(X_feat, apply_calibration=False).astype(np.float32)
    svm_margins = svm_adapter.decision_function_from_features(X_feat).astype(np.float32)
    svm_probs_uncal = stable_softmax(svm_margins).astype(np.float32)
    rf_probs = rf_adapter.predict_proba_from_features(X_feat, apply_calibration=False).astype(np.float32)

    cache: dict[str, Any] = {
        "patch_path": patch_rel_paths,
        "sequence": sequences,
        "frame": frames,
        "split": splits,
        "y_true": y_true,
        "cnn_logits": cnn_logits,
        "cnn_probs": cnn_probs,
        "knn_probs": knn_probs,
        "svm_margins": svm_margins,
        "svm_probs_uncalibrated": svm_probs_uncal,
        "rf_probs": rf_probs,
        "cnn_pred": np.argmax(cnn_probs, axis=1).astype(np.int64),
        "knn_pred": np.argmax(knn_probs, axis=1).astype(np.int64),
        "svm_pred": np.argmax(svm_probs_uncal, axis=1).astype(np.int64),
        "rf_pred": np.argmax(rf_probs, axis=1).astype(np.int64),
    }
    summary = validate_prediction_cache(cache)

    out_npz = Path(output_path)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **cache)
    meta_path = out_npz.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "split": split,
                "max_samples": max_samples,
                "used_precomputed_features": bool(
                    use_precomputed_features and features_npz_path is not None and Path(features_npz_path).is_file()
                ),
                **summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cache


def load_prediction_cache(path: str | Path) -> dict[str, Any]:
    """Load an NPZ prediction cache into memory and validate its integrity."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Prediction cache not found: {p}")
    with np.load(p, allow_pickle=False) as npz:
        cache = {k: npz[k] for k in npz.files}
    validate_prediction_cache(cache)
    return cache


def slice_prediction_cache(cache: Mapping[str, Any], indices: Sequence[int] | np.ndarray) -> dict[str, Any]:
    """Extract an aligned slice of a prediction cache dictionary."""
    idx = np.asarray(indices, dtype=np.int64)
    return {k: np.asarray(v)[idx] for k, v in cache.items()}


def build_validation_splits(
    cache: Mapping[str, Any],
    ratios: tuple[float, float, float] = (0.30, 0.40, 0.30),
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Construct frame-block validation subsets (`calibration`, `tuning`, `eval`) + LOSO folds.

    Why frame-block per sequence + LOSO diagnostic folds:
    In `rugd_hard_surface_data`, Validation (`32,940` patches) contains only 3 sequences
    (`park-8`, `trail-4`, `village`), and NO single sequence contains all 4 classes
    (`park-8` has 0 gravel, `village` has 0 mulch, `trail-4` has only 1 hard_surface).
    Therefore, a disjoint sequence-level 3-way split cannot represent all 4 classes in each
    subset. To avoid random patch-level shuffling across correlated adjacent frames, this
    function partitions each sequence's chronologically sorted frames into contiguous
    non-overlapping frame blocks while ALSO building 3-fold Leave-One-Sequence-Out (LOSO)
    indices for sequence-level cross-checks.
    """
    r_cal, r_tune, r_eval = (float(r) for r in ratios)
    if abs((r_cal + r_tune + r_eval) - 1.0) > 1e-6 or min(ratios) <= 0.0:
        raise ValueError(f"Split ratios must be positive and sum to 1.0, got {ratios}")

    sequences = np.asarray(cache["sequence"], dtype=str)
    frames = np.asarray(cache["frame"], dtype=str)
    patch_paths = np.asarray(cache["patch_path"], dtype=str)
    y_true = np.asarray(cache["y_true"], dtype=np.int64)

    cal_idx: list[int] = []
    tune_idx: list[int] = []
    eval_idx: list[int] = []

    unique_seqs = sorted(set(sequences.tolist()))
    sequence_class_audit: dict[str, dict[str, int]] = {}

    for seq in unique_seqs:
        seq_mask = sequences == seq
        seq_row_indices = np.flatnonzero(seq_mask)
        seq_y = y_true[seq_row_indices]
        sequence_class_audit[seq] = {
            str(class_names[c]): int(np.sum(seq_y == c)) for c in range(len(class_names))
        }

        unique_frames = sorted(set(frames[seq_row_indices].tolist()), key=_natural_frame_sort_key)
        n_frames = len(unique_frames)
        if n_frames < 10:
            # Tiny edge-case fallback (e.g., minuscule unit test)
            if n_frames < 3:
                n_cal = max(1, int(round(r_cal * len(seq_row_indices))))
                n_tune = max(1, int(round(r_tune * len(seq_row_indices))))
                cal_idx.extend(seq_row_indices[:n_cal].tolist())
                tune_idx.extend(seq_row_indices[n_cal : n_cal + n_tune].tolist())
                eval_idx.extend(seq_row_indices[n_cal + n_tune :].tolist())
                continue
            c1 = max(1, int(round(r_cal * n_frames)))
            c2 = max(c1 + 1, int(round((r_cal + r_tune) * n_frames)))
            if c2 >= n_frames:
                c2 = n_frames - 1
                c1 = min(c1, c2 - 1)
            cal_frames = set(unique_frames[:c1])
            tune_frames = set(unique_frames[c1:c2])
            eval_frames = set(unique_frames[c2:])
            frame_to_subset = {fr: ("calibration" if fr in cal_frames else ("tuning" if fr in tune_frames else "eval")) for fr in unique_frames}
        else:
            # 20 contiguous temporal frame blocks per sequence (~30/40/30) so localized classes
            # such as park-8 hard_surface appear in all three subsets without random frame leakage.
            pattern_20 = [
                "calibration", "tuning", "eval", "tuning", "calibration",
                "eval", "tuning", "calibration", "tuning", "eval",
            ] * 2
            n_blocks = 20 if n_frames >= 60 else 10
            chunks = np.array_split(unique_frames, n_blocks)
            frame_to_subset = {}
            for chunk, target_sub in zip(chunks, pattern_20[:n_blocks]):
                for fr in chunk:
                    frame_to_subset[str(fr)] = target_sub

        for row_i in seq_row_indices:
            fr = frames[int(row_i)]
            sub_name = frame_to_subset[fr]
            if sub_name == "calibration":
                cal_idx.append(int(row_i))
            elif sub_name == "tuning":
                tune_idx.append(int(row_i))
            else:
                eval_idx.append(int(row_i))

    # Track frame indices adjacent (+/-1) to cross-subset temporal boundaries
    boundary_frame_ids: set[str] = set()
    for seq in unique_seqs:
        seq_rows = np.flatnonzero(sequences == seq)
        uframes = sorted(set(frames[seq_rows].tolist()), key=_natural_frame_sort_key)
        if len(uframes) >= 3:
            # Determine assigned subset per unique frame
            row_sub = {}
            cal_s, tune_s = set(cal_idx), set(tune_idx)
            for ri in seq_rows:
                row_sub[frames[int(ri)]] = "calibration" if int(ri) in cal_s else ("tuning" if int(ri) in tune_s else "eval")
            for k in range(len(uframes) - 1):
                if row_sub.get(uframes[k]) != row_sub.get(uframes[k + 1]):
                    boundary_frame_ids.add(f"{seq}::{uframes[k]}")
                    boundary_frame_ids.add(f"{seq}::{uframes[k + 1]}")

    indices_by_subset = {
        "calibration": np.sort(np.asarray(cal_idx, dtype=np.int64)),
        "tuning": np.sort(np.asarray(tune_idx, dtype=np.int64)),
        "eval": np.sort(np.asarray(eval_idx, dtype=np.int64)),
    }

    # Verify zero sample or (sequence, frame) leakage across the 3 subsets when n_frames >= 3
    subset_metadata: dict[str, Any] = {}
    for name, idx in indices_by_subset.items():
        y_sub = y_true[idx]
        fids = [f"{sequences[i]}::{frames[i]}" for i in idx]
        subset_metadata[name] = {
            "count": int(len(idx)),
            "sequences": sorted(set(sequences[idx].tolist())),
            "unique_frames": int(len({(sequences[i], frames[i]) for i in idx})),
            "boundary_patch_count": int(sum(1 for fid in fids if fid in boundary_frame_ids)),
            "class_counts": {
                str(class_names[c]): int(np.sum(y_sub == c)) for c in range(len(class_names))
            },
            "sample_ids": patch_paths[idx].tolist(),
            "sequence_ids": sequences[idx].tolist(),
            "frame_ids": fids,
        }

    # Verify strict zero frame overlap across subsets
    cal_f = set(subset_metadata["calibration"]["frame_ids"])
    tune_f = set(subset_metadata["tuning"]["frame_ids"])
    eval_f = set(subset_metadata["eval"]["frame_ids"])
    if not (cal_f.isdisjoint(tune_f) and cal_f.isdisjoint(eval_f) and tune_f.isdisjoint(eval_f)):
        raise ValueError("Frame overlap detected between validation sub-splits!")

    loso_folds = []
    for held_seq in unique_seqs:
        val_mask = sequences == held_seq
        loso_folds.append({
            "held_out_sequence": held_seq,
            "train_indices": np.flatnonzero(~val_mask).tolist(),
            "eval_indices": np.flatnonzero(val_mask).tolist(),
            "eval_class_counts": sequence_class_audit[held_seq],
        })

    result = {
        "strategy": "contiguous_temporal_frame_block_per_sequence",
        "methodological_note": (
            "Validation contains 3 sequences and none has all 4 classes; 20-block contiguous temporal frame "
            "partitioning per sequence (30/40/30) eliminates frame/patch leakage while representing all 4 classes "
            "in calibration, tuning, and eval subsets. Subsets within the same sequence remain temporally "
            "correlated across block boundaries, and Validation was already used to select base models."
        ),
        "ratios": {"calibration": r_cal, "tuning": r_tune, "eval": r_eval},
        "sequence_class_audit": sequence_class_audit,
        "boundary_frame_count": int(len(boundary_frame_ids)),
        "boundary_frame_ids": sorted(boundary_frame_ids),
        "indices": {k: v.tolist() for k, v in indices_by_subset.items()},
        "subsets": subset_metadata,
        "loso_folds": loso_folds,
    }

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result
