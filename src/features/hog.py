"""HOG descriptor matching Dũng's rugd_features.py (0.0 float32 diff on verified patches)."""

import numpy as np
from PIL import Image
from skimage.feature import hog

from .color_histogram import validate_rgb


def extract_hog(image: np.ndarray) -> np.ndarray:
    """Return 1764 features using Pillow L, 9 orientations, 8px cells, 2×2 blocks."""
    gray = np.asarray(Image.fromarray(validate_rgb(image)).convert('L'))
    features = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), block_norm='L2-Hys',
                   transform_sqrt=False, visualize=False, feature_vector=True)
    if features.shape != (1764,):
        raise ValueError(f'Unexpected HOG dimension: {features.shape}')
    return features.astype(np.float32)
