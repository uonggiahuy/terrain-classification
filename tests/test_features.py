"""Offline synthetic tests for descriptors, integrity checks and streaming exports."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from src.features.color_histogram import extract_color_histogram
from src.features.dataset_features import audit_csv, export_dataset, validate_metadata
from src.features.feature_extractor import FeatureExtractor
from src.features.hog import extract_hog
from src.features.lbp import extract_lbp


class FeatureTests(unittest.TestCase):
    """Verify image semantics and row alignment without external data."""

    def setUp(self) -> None:
        self.extractor = FeatureExtractor()
        self.image = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    def dataset(self, root: Path) -> tuple[pd.DataFrame, Path]:
        """Create interleaved splits with distinct images and disjoint sequences."""
        rows, vectors = [], []
        for i, (split, label) in enumerate(zip(
                ('train', 'val', 'test', 'train', 'val', 'test'),
                ('grass', 'mulch', 'hard_surface', 'gravel', 'hard_surface', 'grass'))):
            path = f'patches/{split}/{label}/seq{i}/frame{i}_x0_y0.png'
            target = root / path
            target.parent.mkdir(parents=True)
            image = np.roll(self.image, i * 5, axis=0)
            Image.fromarray(image).save(target)
            rows.append(dict(patch_path=path, split=split, sequence=f'seq{i}', frame=f'frame{i}',
                             x=0, y=0, size=64, label=label, purity=1.0))
            vectors.append(self.extractor.extract(image))
        metadata = pd.DataFrame(rows)
        metadata.to_csv(root / 'manifest.csv', index=False)
        source = root.parent / 'features.csv'
        pd.concat([metadata, pd.DataFrame(vectors, columns=self.extractor.get_feature_names())],
                  axis=1).to_csv(source, index=False)
        return metadata, source

    def test_descriptor_contracts(self) -> None:
        """Check sizes, normalization, finite values, constant inputs and repeatability."""
        for image in (self.image, np.zeros_like(self.image), np.full_like(self.image, 255)):
            hsv, lbp, hog = (f(image) for f in (extract_color_histogram, extract_lbp, extract_hog))
            for vector, size in ((hsv, 48), (lbp, 10), (hog, 1764)):
                self.assertEqual(vector.shape, (size,))
                self.assertEqual(vector.dtype, np.float32)
                self.assertTrue(np.isfinite(vector).all())
            np.testing.assert_allclose(hsv.reshape(3, 16).sum(axis=1), 1)
            self.assertAlmostEqual(float(lbp.sum()), 1, places=6)
            fused = self.extractor.extract(image)
            np.testing.assert_array_equal(fused, np.concatenate([hsv, lbp, hog]))
            np.testing.assert_array_equal(fused, self.extractor.extract(image))
        self.assertEqual(len(set(self.extractor.get_feature_names())), 1822)
        self.assertEqual(self.extractor.extract_batch([]).shape, (0, 1822))

    def test_input_and_file_contract(self) -> None:
        """Reject incorrect shape/dtype and corrupt images; path and array APIs agree."""
        for image in (self.image[:32], self.image[..., 0], self.image.astype(float)):
            with self.assertRaises(ValueError):
                self.extractor.extract(image)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'image.png'
            Image.fromarray(self.image).save(path)
            np.testing.assert_array_equal(self.extractor.extract_from_path(path),
                                          self.extractor.extract(self.image))
            path.write_text('not an image')
            with self.assertRaisesRegex(ValueError, 'Cannot read patch'):
                self.extractor.extract_from_path(path)
            import yaml
            config = self.extractor.config.copy()
            config['input_channels'] = 'BGR'
            config_path = Path(temp) / 'features.yaml'
            config_path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, 'Unsupported feature configuration'):
                FeatureExtractor(config_path)

    def test_csv_audit_conversion_and_cli(self) -> None:
        """Compare sampled vectors and convert without any extraction calls."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'dataset'
            metadata, source = self.dataset(root)
            audit = audit_csv(source, root, chunk_size=1)
            self.assertTrue(audit['valid_for_conversion'], audit)
            self.assertTrue(audit['sampled_numerical_equivalence'])
            output = Path(temp) / 'converted'
            with patch.object(FeatureExtractor, 'extract_from_path', side_effect=AssertionError('recompute')):
                export_dataset(root, output, source, chunk_size=1, export_csv=True)
            expected = pd.read_csv(source)
            mapping = json.loads((output / 'class_mapping.json').read_text())
            self.assertEqual(mapping, {'grass': 0, 'gravel': 1, 'hard_surface': 2, 'mulch': 3})
            for split in ('train', 'val', 'test'):
                part = expected[expected.split == split]
                matrix = np.load(output / split / 'X.npy')
                labels = np.load(output / split / 'y.npy')
                saved_meta = pd.read_csv(output / split / 'metadata.csv')
                np.testing.assert_array_equal(matrix, part[self.extractor.get_feature_names()].to_numpy(np.float32))
                np.testing.assert_array_equal(labels, part.label.map(mapping))
                self.assertEqual(saved_meta.patch_path.tolist(), part.patch_path.tolist())
            with self.assertRaises(FileExistsError):
                export_dataset(root, output, source)
            result = subprocess.run([sys.executable, '-m', 'src.features.feature_extractor',
                                     '--mode', 'extract', '--dataset-dir', str(root), '--output-dir',
                                     str(Path(temp) / 'cli'), '--limit', '2'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(np.load(Path(temp) / 'cli/test/X.npy').shape, (0, 1822))

    def test_reject_leakage_schema_and_nonfinite(self) -> None:
        """Reject leakage, changed column order, duplicate paths and nonfinite CSVs."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'dataset'
            metadata, source = self.dataset(root)
            bad = metadata.copy()
            bad.loc[1, 'sequence'] = bad.loc[0, 'sequence']
            with self.assertRaisesRegex(ValueError, 'sequence leakage'):
                validate_metadata(bad, root)
            bad = pd.concat([metadata, metadata.iloc[:1]])
            with self.assertRaisesRegex(ValueError, 'Duplicate patch'):
                validate_metadata(bad, root)
            values = pd.read_csv(source)
            values.iloc[0, 9] = np.inf
            values.to_csv(source, index=False)
            report = audit_csv(source, root, samples_per_group=0)
            self.assertEqual(report['errors']['nonfinite_feature_values'], 1)
            with self.assertRaisesRegex(ValueError, 'CSV audit failed'):
                export_dataset(root, Path(temp) / 'bad', source)
            columns = list(values.columns)
            columns[9], columns[10] = columns[10], columns[9]
            values[columns].to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, 'schema'):
                audit_csv(source, root)

    def test_v2_logical_split_decoupled_from_physical_folder(self) -> None:
        """Accept v2 logical splits whose physical patch_path keeps legacy v1 folders."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'dataset'
            rows, vectors = [], []
            samples = [
                ('patches/val/mulch/creek/creek_00001_x0_y0.png', 'train', 'creek', 'creek_00001', 'mulch'),
                ('patches/train/hard_surface/trail-3/trail3_00001_x0_y0.png', 'test', 'trail-3', 'trail3_00001', 'hard_surface'),
                ('patches/train/grass/trail-4/trail4_00001_x0_y0.png', 'val', 'trail-4', 'trail4_00001', 'grass'),
            ]
            for i, (path, split, seq, frame, label) in enumerate(samples):
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                image = np.roll(self.image, i * 7, axis=0)
                Image.fromarray(image).save(target)
                rows.append(dict(patch_path=path, split=split, sequence=seq, frame=frame,
                                 x=0, y=0, size=64, label=label, purity=1.0))
                vectors.append(self.extractor.extract(image))
            v2_manifest = root.parent / 'manifest_full.csv'
            v2_splits = root.parent / 'sequence_splits_new.csv'
            pd.DataFrame(rows).to_csv(v2_manifest, index=False)
            pd.DataFrame([
                {'sequence': 'creek', 'split': 'train'},
                {'sequence': 'trail-3', 'split': 'test'},
                {'sequence': 'trail-4', 'split': 'val'},
            ]).to_csv(v2_splits, index=False)
            source = root.parent / 'features_new_split.csv'
            pd.concat([pd.DataFrame(rows), pd.DataFrame(vectors, columns=self.extractor.get_feature_names())],
                      axis=1).to_csv(source, index=False)

            audit = audit_csv(source, root, chunk_size=1, manifest_path=v2_manifest,
                              sequence_splits_path=v2_splits)
            self.assertTrue(audit['valid_for_conversion'], audit)
            self.assertTrue(audit['sampled_numerical_equivalence'])

            output = Path(temp) / 'exported_v2'
            with patch.object(FeatureExtractor, 'extract_from_path', side_effect=AssertionError('recompute')):
                export_dataset(root, output, source, chunk_size=1,
                               manifest_path=v2_manifest, sequence_splits_path=v2_splits)
            self.assertEqual(np.load(output / 'train/X.npy').shape, (1, 1822))
            self.assertEqual(np.load(output / 'val/X.npy').shape, (1, 1822))
            self.assertEqual(np.load(output / 'test/X.npy').shape, (1, 1822))

            leaked = pd.DataFrame(rows).copy()
            leaked.loc[1, 'sequence'] = 'creek'
            leaked.loc[1, 'patch_path'] = 'patches/train/hard_surface/creek/trail3_00001_x0_y0.png'
            leaked_file = root / 'patches/train/hard_surface/creek/trail3_00001_x0_y0.png'
            leaked_file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(self.image).save(leaked_file)
            with self.assertRaisesRegex(ValueError, 'sequence leakage'):
                validate_metadata(leaked, root)


if __name__ == '__main__':
    unittest.main()
