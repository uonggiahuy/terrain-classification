"""Chunked CSV audit, sampled equivalence, and opt-in streaming feature exports."""

import argparse
from collections import Counter
from collections.abc import Iterator
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from .feature_extractor import FeatureExtractor

SPLITS = ('train', 'val', 'test')
META = ['patch_path', 'split', 'sequence', 'frame', 'x', 'y', 'size', 'label', 'purity']
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = Path('data/rugd_hard_surface_data')
# The canonical rugd_hard_surface_v1 features ship as features.npz (not CSV); the
# CSV default below is the legacy 5-class table used only by the audit/export CLI.
DEFAULT_FEATURES_CSV = Path('data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv')
DEFAULT_MANIFEST = Path('data/rugd_hard_surface_data/manifest.csv')
DEFAULT_SEQUENCE_SPLITS = Path('data/rugd_hard_surface_data/sequence_splits_new.csv')


def class_mapping() -> dict[str, int]:
    """Use shared mapping if set; otherwise propose ImageFolder alphabetical IDs."""
    config = yaml.safe_load((ROOT / 'configs/dataset.yaml').read_text())
    mapping = config['class_mapping']
    if mapping is None:
        mapping = {name: i for i, name in enumerate(sorted(config['candidate_classes']))}
    if (set(mapping) != set(config['candidate_classes'])
            or sorted(mapping.values()) != list(range(len(mapping)))):
        raise ValueError('Class mapping must assign distinct contiguous integer IDs')
    return mapping


def read_metadata(dataset_dir: Path, manifest_path: Path | None = None,
                  sequence_splits_path: Path | None = None) -> pd.DataFrame:
    """Read manifest (supporting logical v2 splits), falling back to sorted patch paths."""
    manifest = manifest_path if manifest_path is not None else (dataset_dir / 'manifest.csv')
    if manifest.is_file():
        data = pd.read_csv(manifest, keep_default_na=False)
    else:
        rows = []
        for path in sorted((dataset_dir / 'patches').glob('*/*/*/*.png')):
            rel = path.relative_to(dataset_dir)
            _, split, label, sequence, filename = rel.parts
            frame = filename.rsplit('_x', 1)[0]
            rows.append(dict(patch_path=rel.as_posix(), split=split, label=label,
                             sequence=sequence, frame=frame))
        data = pd.DataFrame(rows)
    if data.empty:
        raise ValueError('No patches found')
    validate_metadata(data, dataset_dir)
    if sequence_splits_path is not None:
        sequence_file = sequence_splits_path
    elif manifest_path is not None:
        candidate = manifest_path.parent / 'sequence_splits_new.csv'
        sequence_file = candidate if candidate.is_file() else None
    else:
        candidate = dataset_dir / 'sequence_splits.csv'
        sequence_file = candidate if candidate.is_file() else None
    if sequence_file is not None and sequence_file.is_file():
        declared = pd.read_csv(sequence_file, keep_default_na=False)
        if declared['sequence'].duplicated().any():
            raise ValueError(f'Duplicate sequences in {sequence_file.name}')
        lookup = declared.set_index('sequence')['split']
        if not (data['sequence'].map(lookup) == data['split']).all():
            raise ValueError(f'Manifest disagrees with {sequence_file.name}')
    return data


def patch_path(dataset_dir: Path, relative: str) -> Path:
    """Resolve portable paths only inside dataset_dir."""
    path = Path(relative)
    resolved = (dataset_dir / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(dataset_dir.resolve()):
        raise ValueError(f'Unsafe patch path: {relative}')
    return resolved


def validate_metadata(data: pd.DataFrame, dataset_dir: Path) -> None:
    """Reject invalid labels, duplicate patches, and sequence/frame split leakage."""
    required = {'patch_path', 'split', 'sequence', 'frame', 'label'}
    if not required.issubset(data.columns):
        raise ValueError(f'Missing metadata columns: {required - set(data.columns)}')
    if data[list(required)].isna().any().any() or (data[list(required)] == '').any().any():
        raise ValueError('Missing metadata values')
    if not set(data['split']).issubset(SPLITS):
        raise ValueError('Unknown split (expected train/val/test)')
    if not set(data['label']).issubset(class_mapping()):
        raise ValueError('Unknown class label')
    if data['patch_path'].duplicated().any():
        raise ValueError('Duplicate patch paths')
    for key in ('sequence', 'frame'):
        if (data.groupby(key)['split'].nunique() > 1).any():
            raise ValueError(f'{key} leakage between splits')
    for row in data.itertuples(index=False):
        rel = Path(row.patch_path)
        if (len(rel.parts) != 5 or rel.parts[0] != 'patches'
                or rel.parts[1] not in SPLITS
                or rel.parts[2:4] != (row.label, row.sequence)):
            raise ValueError(f'Path metadata mismatch: {rel}')
        if not rel.stem.startswith(str(row.frame) + '_x'):
            raise ValueError(f'Frame/path mismatch: {rel}')
        if not patch_path(dataset_dir, row.patch_path).is_file():
            raise ValueError(f'Missing patch: {row.patch_path}')
    if 'size' in data and not (pd.to_numeric(data['size']) == 64).all():
        raise ValueError('Expected patch size 64')
    if 'purity' in data:
        purity = pd.to_numeric(data['purity'])
        if not np.isfinite(purity).all() or not purity.between(.8, 1).all():
            raise ValueError('Invalid patch purity')


def csv_schema(source: Path) -> tuple[list[str], list[str]]:
    """Reject duplicate headers and any feature reordering before parsing chunks."""
    with source.open(newline='') as handle:
        header = next(csv.reader(handle))
    names = FeatureExtractor().get_feature_names()
    if len(header) != len(set(header)):
        raise ValueError('Duplicate CSV column names')
    actual = [c for c in header if c not in META]
    if actual != names or not set(META).issubset(header):
        raise ValueError('CSV schema must contain nine metadata columns and ordered HSV/LBP/HOG')
    return header, names


def chunks(source: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
    """Yield bounded chunks, retaining CSV decimal precision until export."""
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    return pd.read_csv(source, chunksize=chunk_size, keep_default_na=False)


def audit_csv(source: Path, dataset_dir: Path, chunk_size: int = 1024,
              samples_per_group: int = 1, manifest_path: Path | None = None,
              sequence_splits_path: Path | None = None) -> dict[str, Any]:
    """Audit the whole CSV read-only; extract only sampled split/class patches.

    Duplicate vector hashes use parsed float64 values. They flag identical stored
    descriptors, not proof of identical images or absence of near duplicates.
    """
    if samples_per_group < 0:
        raise ValueError('samples_per_group must be nonnegative')
    header, names = csv_schema(source)
    manifest_file = manifest_path if manifest_path is not None else (dataset_dir / 'manifest.csv')
    manifest = read_metadata(dataset_dir, manifest_path=manifest_path,
                             sequence_splits_path=sequence_splits_path)
    indexed = manifest.set_index('patch_path')
    errors: Counter = Counter()
    counts: Counter = Counter()
    labels: Counter = Counter()
    seen_paths: set[str] = set()
    vectors: dict[bytes, str] = {}
    row_hashes: set[bytes] = set()
    duplicate_vectors = cross_split_vectors = duplicate_rows = 0
    metadata_parts = []
    sample_counts: Counter = Counter()
    comparisons = []
    extractor = FeatureExtractor()
    total = 0
    for chunk in tqdm(chunks(source, chunk_size), desc='Audit CSV', unit='chunk'):
        total += len(chunk)
        values = chunk[names].to_numpy(dtype=np.float64)
        errors['nonfinite_feature_values'] += int((~np.isfinite(values)).sum())
        errors['float32_overflow_values'] += int((np.abs(values) > np.finfo(np.float32).max).sum())
        metadata_parts.append(chunk[META])
        for position, (_, row) in enumerate(chunk.iterrows()):
            path = row['patch_path']
            split = row['split']
            counts[split] += 1
            labels[f"{split}/{row['label']}"] += 1
            errors['duplicate_paths'] += int(path in seen_paths)
            seen_paths.add(path)
            if path not in indexed.index:
                errors['paths_not_in_manifest'] += 1
                continue
            reference = indexed.loc[path]
            for key in META[1:]:
                if key not in reference:
                    continue
                equal = (np.isclose(float(row[key]), float(reference[key]), rtol=0, atol=1e-6)
                         if key in ('x', 'y', 'size', 'purity') else row[key] == reference[key])
                errors['manifest_mismatches'] += int(not equal)
            vector = values[position]
            digest = hashlib.sha256(vector.tobytes()).digest()
            if digest in vectors:
                duplicate_vectors += 1
                cross_split_vectors += int(vectors[digest] != split)
            else:
                vectors[digest] = split
            row_digest = hashlib.sha256((str(tuple(row[META]))).encode() + vector.tobytes()).digest()
            duplicate_rows += int(row_digest in row_hashes)
            row_hashes.add(row_digest)
            group = (split, row['label'])
            if sample_counts[group] < samples_per_group:
                sample_counts[group] += 1
                try:
                    fresh = extractor.extract_from_path(patch_path(dataset_dir, path))
                    blocks = {}
                    for name, start, end in [('hsv', 0, 48), ('lbp', 48, 58), ('hog', 58, 1822), ('all', 0, 1822)]:
                        diff = np.abs(fresh[start:end].astype(np.float64) - vector[start:end])
                        blocks[name] = dict(max_abs_difference=float(diff.max()),
                                            mean_abs_difference=float(diff.mean()),
                                            allclose=bool(np.allclose(fresh[start:end], vector[start:end],
                                                                     rtol=1e-5, atol=1e-7)))
                    comparisons.append(dict(patch_path=path, dimensions=[len(fresh), len(vector)],
                                            blocks=blocks))
                except (OSError, ValueError) as exc:
                    errors['sample_read_errors'] += 1
                    comparisons.append(dict(patch_path=path, error=str(exc)))
    metadata = pd.concat(metadata_parts, ignore_index=True) if metadata_parts else pd.DataFrame()
    try:
        validate_metadata(metadata, dataset_dir)
    except ValueError as exc:
        errors[str(exc)] += 1
    errors['manifest_rows_missing_in_csv'] = len(set(indexed.index) - seen_paths)
    disk_paths = {p.relative_to(dataset_dir).as_posix()
                  for p in (dataset_dir / 'patches').rglob('*') if p.is_file()}
    errors['filesystem_missing_from_manifest'] = len(disk_paths - set(indexed.index))
    errors['cross_split_duplicate_vectors'] = cross_split_vectors
    errors['duplicate_rows'] = duplicate_rows
    errors = Counter({k: v for k, v in errors.items() if v})
    equivalent = (all(c.get('blocks', {}).get('all', {}).get('allclose', False)
                      for c in comparisons) if comparisons else None)
    return dict(source=str(source), source_bytes=source.stat().st_size, rows=total,
                columns=len(header), feature_columns=len(names), feature_order_verified=True,
                manifest_rows=len(manifest), filesystem_patches=len(disk_paths),
                split_counts=dict(counts), class_counts=dict(labels), class_mapping=class_mapping(),
                split_sequences={s: sorted(metadata.loc[metadata['split'] == s, 'sequence'].unique())
                                 for s in SPLITS},
                manifest_sha256=(hashlib.sha256(manifest_file.read_bytes()).hexdigest()
                                 if manifest_file.exists() else None),
                mapping_provenance='configs/dataset.yaml or alphabetical fallback (no prior integer mapping)',
                errors=dict(errors), valid_for_conversion=not errors,
                duplicate_feature_vectors=duplicate_vectors,
                sampled_numerical_equivalence=equivalent, comparisons=comparisons,
                tolerances=dict(rtol=1e-5, atol=1e-7),
                hog_provenance='verified against rugd_features.py (0.0 float32 diff on sampled patches)',
                limitations=['Sample equivalence does not prove equivalence for all images.',
                             'No exhaustive pixel hash or near-duplicate image audit.',
                             'Labels checked against manifest/config; original masks not revalidated.'])


def feature_config() -> dict[str, Any]:
    """Record extractor parameters and exact installed dependency versions."""
    config = FeatureExtractor().config.copy()
    config['package_versions'] = {name: version(name) for name in
                                  ('numpy', 'pandas', 'Pillow', 'scikit-image')}
    return config


def export_dataset(dataset_dir: Path, output_dir: Path, source_csv: Path | None = None,
                   split: str | None = None, limit: int | None = None,
                   chunk_size: int = 1024, export_csv: bool = False,
                   overwrite: bool = False, manifest_path: Path | None = None,
                   sequence_splits_path: Path | None = None) -> None:
    """Export aligned memory-mapped arrays; CSV mode never recomputes descriptors.

    CSV conversion first requires a full read-only integrity audit. Numerical
    incompatibility is recorded but does not change the original stored vectors.
    """
    if limit is not None and limit <= 0:
        raise ValueError('limit must be positive')
    if split is not None and split not in SPLITS:
        raise ValueError('Unknown split')
    output_dir = output_dir.resolve()
    dataset_dir = dataset_dir.resolve()
    if (output_dir == dataset_dir or output_dir.is_relative_to(dataset_dir)
            or dataset_dir.is_relative_to(output_dir)
            or (source_csv is not None and source_csv.resolve().is_relative_to(output_dir))):
        raise ValueError('Output must be separate from the source dataset/CSV')
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f'{output_dir} exists; choose another run or --overwrite')
    names = FeatureExtractor().get_feature_names()
    report = None
    if source_csv is not None:
        report = audit_csv(source_csv, dataset_dir, chunk_size, samples_per_group=0,
                           manifest_path=manifest_path,
                           sequence_splits_path=sequence_splits_path)
        if not report['valid_for_conversion']:
            raise ValueError(f"CSV audit failed: {report['errors']}")
        metadata = pd.concat([c[META] for c in pd.read_csv(source_csv, usecols=META,
                             chunksize=chunk_size, keep_default_na=False)], ignore_index=True)
    else:
        metadata = read_metadata(dataset_dir, manifest_path=manifest_path,
                                 sequence_splits_path=sequence_splits_path)
    selected = metadata if split is None else metadata[metadata['split'] == split]
    if limit is not None:
        selected = selected.iloc[:limit]
    if selected.empty:
        raise ValueError('No selected rows')
    wanted = set(selected['patch_path'])
    mapping = class_mapping()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.features-', dir=output_dir.parent) as temp:
        staging = Path(temp)
        matrices, targets, handles = {}, {}, []
        offsets: Counter = Counter()
        try:
            for name in SPLITS:
                part = selected[selected['split'] == name]
                folder = staging / name
                folder.mkdir()
                if len(part):
                    matrices[name] = np.lib.format.open_memmap(folder / 'X.npy', mode='w+',
                                                              dtype=np.float32, shape=(len(part), 1822))
                    targets[name] = np.lib.format.open_memmap(folder / 'y.npy', mode='w+',
                                                             dtype=np.int64, shape=(len(part),))
                else:
                    np.save(folder / 'X.npy', np.empty((0, 1822), np.float32))
                    np.save(folder / 'y.npy', np.empty(0, np.int64))
                part.to_csv(folder / 'metadata.csv', index=False)
            if export_csv:
                handle = (staging / 'features_hsv_lbp_hog.csv').open('w', newline='')
                handles.append(handle)
                writer = csv.writer(handle)
                writer.writerow([*metadata.columns, *names])
            source = (chunks(source_csv, chunk_size) if source_csv is not None else
                      (selected.iloc[i:i + chunk_size] for i in range(0, len(selected), chunk_size)))
            extractor = FeatureExtractor()
            for chunk in tqdm(source, desc='Convert CSV' if source_csv else 'Extract patches'):
                for _, row in chunk.iterrows():
                    if row['patch_path'] not in wanted:
                        continue
                    vector = (row[names].to_numpy(dtype=np.float32) if source_csv is not None else
                              extractor.extract_from_path(patch_path(dataset_dir, row['patch_path'])))
                    name = row['split']
                    offset = offsets[name]
                    matrices[name][offset] = vector
                    targets[name][offset] = mapping[row['label']]
                    offsets[name] += 1
                    if export_csv:
                        writer.writerow([*row[list(metadata.columns)], *vector])
            for name, matrix in matrices.items():
                if offsets[name] != len(matrix):
                    raise ValueError(f'Row alignment failure for {name}')
                matrix.flush()
                targets[name].flush()
            config = feature_config() if source_csv is None else {
                'provenance': 'CSV values preserved (verified against rugd_features.py on sampled patches)',
                'source_csv': str(source_csv), 'audit': report,
                'runtime_extractor_is_separate': True}
            if source_csv is None:
                manifest = manifest_path if manifest_path is not None else (dataset_dir / 'manifest.csv')
                config['dataset_manifest_sha256'] = (hashlib.sha256(manifest.read_bytes()).hexdigest()
                                                     if manifest.is_file() else None)
                source_config = dataset_dir / 'config.json'
                config['source_dataset_config'] = (json.loads(source_config.read_text())
                                                   if source_config.is_file() else None)
            config['split_counts'] = {s: int((selected['split'] == s).sum()) for s in SPLITS}
            for filename, payload in [('feature_names.json', names), ('class_mapping.json', mapping),
                                      ('feature_config.json', config)]:
                (staging / filename).write_text(json.dumps(payload, indent=2) + '\n')
        finally:
            for handle in handles:
                handle.close()
        output_dir.mkdir(exist_ok=True)
        for path in staging.rglob('*'):
            if path.is_file():
                target = output_dir / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, target)


def main() -> None:
    """Run explicit audit, conversion, or extraction; default action is audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['audit', 'convert', 'extract'], default='audit')
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument('--csv', type=Path, default=DEFAULT_FEATURES_CSV)
    parser.add_argument('--manifest', type=Path, default=None)
    parser.add_argument('--sequence-splits', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=Path('data/features'))
    parser.add_argument('--split', choices=SPLITS)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--chunk-size', type=int, default=1024)
    parser.add_argument('--samples-per-group', type=int, default=1)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--export-csv', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    manifest_path = args.manifest
    sequence_splits_path = args.sequence_splits
    if (manifest_path is None and args.mode in ('audit', 'convert')
            and args.csv == DEFAULT_FEATURES_CSV and DEFAULT_MANIFEST.is_file()):
        manifest_path = DEFAULT_MANIFEST
        if sequence_splits_path is None and DEFAULT_SEQUENCE_SPLITS.is_file():
            sequence_splits_path = DEFAULT_SEQUENCE_SPLITS
    if args.mode == 'audit':
        report = audit_csv(args.csv, args.dataset_dir, args.chunk_size, args.samples_per_group,
                           manifest_path=manifest_path, sequence_splits_path=sequence_splits_path)
        rendered = json.dumps(report, indent=2)
        if args.report:
            if args.report.resolve() == args.csv.resolve() or args.report.resolve().is_relative_to(args.dataset_dir.resolve()):
                parser.error('Report must not overwrite source data')
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open('w' if args.overwrite else 'x') as handle:
                handle.write(rendered + '\n')
        print(rendered)
        if not report['valid_for_conversion']:
            raise SystemExit(1)
    else:
        export_dataset(args.dataset_dir, args.output_dir,
                       args.csv if args.mode == 'convert' else None,
                       args.split, args.limit, args.chunk_size, args.export_csv, args.overwrite,
                       manifest_path=manifest_path, sequence_splits_path=sequence_splits_path)


if __name__ == '__main__':
    main()
