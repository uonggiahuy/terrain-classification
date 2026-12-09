"""Shared deterministic RGB feature API and explicit dataset-processing CLI."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from .color_histogram import extract_color_histogram, validate_rgb
from .hog import extract_hog
from .lbp import extract_lbp


class FeatureExtractor:
    """Fuse HSV, LBP, HOG in the order recorded in configs/features.yaml."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        """Validate the recorded config against the implemented fixed descriptor."""
        path = Path(config_path) if config_path else Path(__file__).resolve().parents[2] / 'configs/features.yaml'
        self.config = yaml.safe_load(path.read_text())
        expected = {
            'feature_order': ['color_histogram', 'lbp', 'hog'],
            'input_size': [64, 64], 'input_dtype': 'uint8',
            'input_channels': 'RGB', 'resize': False, 'output_dimension': 1822,
            'color_histogram': {'color_space': 'Pillow-HSV', 'bins_per_channel': 16,
                                'range': [0, 256], 'normalization': 'l1_per_channel',
                                'output_dimension': 48},
            'lbp': {'grayscale': 'Pillow-L', 'points': 8, 'radius': 1,
                    'method': 'uniform', 'crop_border': 1, 'bins': 10,
                    'normalization': 'l1', 'output_dimension': 10},
            'hog': {'grayscale': 'Pillow-L', 'orientations': 9,
                    'pixels_per_cell': [8, 8], 'cells_per_block': [2, 2],
                    'block_norm': 'L2-Hys', 'transform_sqrt': False,
                    'feature_vector': True, 'output_dimension': 1764},
        }
        for key, value in expected.items():
            actual = self.config.get(key)
            if isinstance(value, dict) and isinstance(actual, dict):
                actual = {k: actual.get(k) for k in value}
            if actual != value:
                raise ValueError(f'Unsupported feature configuration: {key}')

    @property
    def feature_dim(self) -> int:
        """Number of scalar features."""
        return 1822

    def get_feature_names(self) -> list[str]:
        """Return the exact CSV column order."""
        return ([f'hsv_{c}_{i:02d}' for c in 'hsv' for i in range(16)]
                + [f'lbp_{i:02d}' for i in range(10)]
                + [f'hog_{i:04d}' for i in range(1764)])

    def extract(self, image: np.ndarray) -> np.ndarray:
        """Extract one RGB uint8 patch without resizing or learned transforms."""
        image = validate_rgb(image)
        features = np.concatenate([extract_color_histogram(image), extract_lbp(image),
                                   extract_hog(image)]).astype(np.float32)
        if features.shape != (self.feature_dim,) or not np.isfinite(features).all():
            raise ValueError('Invalid feature vector')
        return features

    def extract_from_path(self, image_path: str | Path) -> np.ndarray:
        """Read once with Pillow; reject corrupt files and incorrect dimensions."""
        try:
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert('RGB'))
        except (OSError, ValueError) as exc:
            raise ValueError(f'Cannot read patch {image_path}: {exc}') from exc
        return self.extract(rgb)

    def extract_batch(self, images: Iterable[np.ndarray]) -> np.ndarray:
        """Extract an explicitly supplied in-memory batch in its original order."""
        vectors = [self.extract(image) for image in images]
        return np.stack(vectors) if vectors else np.empty((0, self.feature_dim), np.float32)


if __name__ == '__main__':
    from .dataset_features import main
    main()
