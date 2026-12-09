"""Notebook-compatible uniform LBP with Pillow grayscale and cropped border."""

import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern

from .color_histogram import validate_rgb


def extract_lbp(image: np.ndarray) -> np.ndarray:
    """Return ten L1-normalized bins for P=8, R=1, excluding one-pixel border."""
    gray = np.asarray(Image.fromarray(validate_rgb(image)).convert('L'))
    values = local_binary_pattern(gray, P=8, R=1, method='uniform')[1:-1, 1:-1]
    counts = np.bincount(values.astype(np.intp).ravel(), minlength=10)
    return (counts / counts.sum()).astype(np.float32)
