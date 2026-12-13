"""Batch directory and manifest CSV runner preserving arbitrary spatial metadata.

Processes either:
1. A directory of 64x64 RGB patches (`--input-dir`), OR
2. A manifest CSV (`--manifest`) containing ``image_path`` / ``patch_path`` plus any
   robotics metadata columns (``frame_id``, ``timestamp``, ``patch_bbox``, ``x``,
   ``y``, ``size``, ``camera_pose``, ``world_coordinates``, etc.), preserving every
   input metadata column verbatim without modifying or inferring spatial coordinates.

Import-safe: no CLI execution or file reads on import.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from .model_loader import CANONICAL_CLASS_NAMES, SUPPORTED_MODEL_NAMES, resolve_package_root
from .predictor import TerrainClassifier, validate_rgb_patch_array

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
REQUIRED_OUTPUT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "image_path",
    "predicted_class",
    "class_id",
    "confidence",
    "p_grass",
    "p_gravel",
    "p_hard_surface",
    "p_mulch",
    "early_exit",
    "cnn_confidence",
    "active_models",
    "latency_ms",
)


def _load_rgb_patch_from_file(path: Path) -> np.ndarray:
    """Read an image via Pillow in explicit RGB uint8 format and verify 64x64x3."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return validate_rgb_patch_array(arr)


def _discover_images(input_dir: Path, recursive: bool = True) -> list[Path]:
    """Collect image files under input_dir sorted deterministically."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    files = [
        p for p in iterator
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.relative_to(input_dir).as_posix())


def _resolve_manifest_image_path(
    raw_path: str,
    manifest_dir: Path,
    package_root: Path,
    image_root: Path | None = None,
) -> Path:
    """Resolve an image path from manifest CSV against explicit root, manifest dir, or package root."""
    p = Path(str(raw_path).strip())
    if p.is_absolute():
        return p
    if image_root is not None:
        candidate = image_root / p
        if candidate.is_file():
            return candidate
    for base in (manifest_dir, package_root):
        candidate = base / p
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Image path {raw_path!r} could not be resolved relative to "
        f"{image_root or manifest_dir} or {package_root}."
    )


def run_batch_inference(
    model_name: str = "adaptive_ensemble",
    output_csv: str | Path = "predictions.csv",
    input_dir: str | Path | None = None,
    manifest_csv: str | Path | None = None,
    image_root: str | Path | None = None,
    image_col: str | None = None,
    sample_id_col: str = "sample_id",
    device: str = "auto",
    batch_size: int = 64,
    recursive: bool = True,
    package_root: str | Path | None = None,
    summary_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run batch inference on a directory or manifest CSV and save structured results."""
    if (input_dir is None) == (manifest_csv is None):
        raise ValueError("Provide exactly one of input_dir or manifest_csv.")

    resolved_root = resolve_package_root(package_root)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    classifier = TerrainClassifier(
        model_name=model_name,
        device=device,
        package_root=resolved_root,
    )

    records_meta: list[dict[str, Any]] = []
    extra_columns: list[str] = []
    patch_paths: list[Path] = []
    display_image_paths: list[str] = []
    sample_ids: list[str] = []

    if input_dir is not None:
        in_dir = Path(input_dir).resolve()
        patch_paths = _discover_images(in_dir, recursive=recursive)
        if not patch_paths:
            raise ValueError(f"No supported RGB patch images {IMAGE_EXTENSIONS} found in {in_dir}")
        for idx, p in enumerate(patch_paths):
            rel = p.relative_to(in_dir).as_posix()
            display_image_paths.append(rel)
            sample_ids.append(f"{p.stem}_{idx:06d}")
            records_meta.append({})
    else:
        assert manifest_csv is not None
        man_path = Path(manifest_csv).resolve()
        if not man_path.is_file():
            raise FileNotFoundError(f"Manifest CSV not found: {man_path}")
        df_in = pd.read_csv(man_path, dtype=str, keep_default_na=False)
        if df_in.empty:
            raise ValueError(f"Manifest CSV is empty: {man_path}")

        resolved_img_col = image_col
        if resolved_img_col is None:
            for cand in ("image_path", "patch_path", "path"):
                if cand in df_in.columns:
                    resolved_img_col = cand
                    break
        if resolved_img_col is None or resolved_img_col not in df_in.columns:
            raise KeyError(
                f"Manifest missing image path column ({image_col or 'image_path/patch_path'}). "
                f"Columns found: {list(df_in.columns)}"
            )

        explicit_img_root = Path(image_root).resolve() if image_root is not None else None
        extra_columns = [
            col for col in df_in.columns
            if col not in set(REQUIRED_OUTPUT_COLUMNS)
        ]

        for row_idx, row in df_in.iterrows():
            raw_img = str(row[resolved_img_col])
            resolved_img = _resolve_manifest_image_path(
                raw_img,
                manifest_dir=man_path.parent,
                package_root=resolved_root,
                image_root=explicit_img_root,
            )
            patch_paths.append(resolved_img)
            display_image_paths.append(raw_img)
            if sample_id_col in df_in.columns and str(row[sample_id_col]).strip():
                sample_ids.append(str(row[sample_id_col]))
            else:
                sample_ids.append(f"sample_{int(row_idx):06d}")
            records_meta.append({col: row[col] for col in extra_columns})

    total_samples = len(patch_paths)
    chunk = max(1, int(batch_size))
    rows_out: list[dict[str, Any]] = []
    early_exit_count = 0
    class_counts = {name: 0 for name in CANONICAL_CLASS_NAMES}

    classifier.reset_counters()
    wall_t0 = time.perf_counter()

    for start in range(0, total_samples, chunk):
        end = min(start + chunk, total_samples)
        batch_arrays = [_load_rgb_patch_from_file(p) for p in patch_paths[start:end]]
        batch_preds = classifier.predict_batch(
            batch_arrays,
            metadata_list=records_meta[start:end],
            cnn_batch_size=chunk,
        )
        for offset, pred in enumerate(batch_preds):
            global_idx = start + offset
            probs = pred["probabilities"]
            class_counts[pred["class_name"]] += 1
            if pred["early_exit"] is True:
                early_exit_count += 1

            row_dict: dict[str, Any] = {
                "sample_id": sample_ids[global_idx],
                "image_path": display_image_paths[global_idx],
                "predicted_class": pred["class_name"],
                "class_id": int(pred["class_id"]),
                "confidence": float(pred["confidence"]),
                "p_grass": float(probs[0]),
                "p_gravel": float(probs[1]),
                "p_hard_surface": float(probs[2]),
                "p_mulch": float(probs[3]),
                "early_exit": "" if pred["early_exit"] is None else bool(pred["early_exit"]),
                "cnn_confidence": "" if pred["cnn_confidence"] is None else float(pred["cnn_confidence"]),
                "active_models": "|".join(pred["active_models"]),
                "latency_ms": float(pred["latency_ms"]),
            }
            if pred["metadata"]:
                for col in extra_columns:
                    row_dict[col] = pred["metadata"].get(col, "")
            rows_out.append(row_dict)

    total_seconds = float(time.perf_counter() - wall_t0)
    out_columns = list(REQUIRED_OUTPUT_COLUMNS) + extra_columns
    df_out = pd.DataFrame(rows_out, columns=out_columns)
    df_out.to_csv(out_path, index=False)

    summary = {
        "model_name": classifier.model_name,
        "device": str(classifier.device),
        "total_samples": int(total_samples),
        "batch_size": int(chunk),
        "wall_seconds": total_seconds,
        "throughput_patches_per_sec": float(total_samples / total_seconds) if total_seconds > 0 else 0.0,
        "early_exit_count": int(early_exit_count) if classifier.model_name == "adaptive_ensemble" else None,
        "early_exit_rate": float(early_exit_count / total_samples)
        if (classifier.model_name == "adaptive_ensemble" and total_samples > 0)
        else None,
        "predicted_class_counts": class_counts,
        "preserved_metadata_columns": extra_columns,
        "component_call_counts": classifier.get_call_counts(),
        "output_csv": str(out_path.resolve()),
    }
    if summary_json is not None:
        sum_path = Path(summary_json)
        sum_path.parent.mkdir(parents=True, exist_ok=True)
        sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for folder or manifest batch inference."""
    parser = argparse.ArgumentParser(
        description="Run terrain patch classification on an image folder or metadata manifest CSV."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--input-dir",
        type=str,
        help="Directory of 64x64 RGB patches (.png/.jpg/.jpeg/.bmp/.webp).",
    )
    src_group.add_argument(
        "--manifest",
        type=str,
        help="Input manifest CSV containing image_path (or patch_path) and optional robotics metadata.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output CSV path for predictions and preserved metadata.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="adaptive_ensemble",
        choices=list(SUPPORTED_MODEL_NAMES),
        help="Terrain model to run (default: adaptive_ensemble).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto', 'cpu', or 'cuda' (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Inference batch size (default: 64).",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default=None,
        help="Optional root directory for resolving relative paths inside --manifest.",
    )
    parser.add_argument(
        "--image-col",
        type=str,
        default=None,
        help="Optional image path column name in --manifest (auto-detects image_path or patch_path).",
    )
    parser.add_argument(
        "--sample-id-col",
        type=str,
        default="sample_id",
        help="Sample ID column name in --manifest (default: sample_id).",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only scan top-level directory when using --input-dir.",
    )
    parser.add_argument(
        "--package-root",
        type=str,
        default=None,
        help="Optional override path to repository root.",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional JSON path to save batch execution summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for batch terrain inference."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_batch_inference(
        model_name=args.model,
        output_csv=args.output,
        input_dir=args.input_dir,
        manifest_csv=args.manifest,
        image_root=args.image_root,
        image_col=args.image_col,
        sample_id_col=args.sample_id_col,
        device=args.device,
        batch_size=args.batch_size,
        recursive=not args.no_recursive,
        package_root=args.package_root,
        summary_json=args.summary_json,
    )
    print(json.dumps(summary, indent=2))
    return 0


__all__ = [
    "REQUIRED_OUTPUT_COLUMNS",
    "build_arg_parser",
    "main",
    "run_batch_inference",
]


if __name__ == "__main__":
    raise SystemExit(main())
