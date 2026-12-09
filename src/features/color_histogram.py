"""Pillow HSV histograms matching Dũng's notebook (H, S, V order)."""

import numpy as np
from PIL import Image


def validate_rgb(image: np.ndarray) -> np.ndarray:
    """Require a 64×64 RGB uint8 patch; OpenCV callers must convert BGR first."""
    image = np.asarray(image)
    if image.shape != (64, 64, 3) or image.dtype != np.uint8:
        raise ValueError('Expected RGB uint8 with shape (64, 64, 3); no implicit resize/cast')
    return image


def extract_color_histogram(image: np.ndarray) -> np.ndarray:
    """Return 48 float32 features: 16 normalized bins per Pillow HSV channel."""
    hsv = np.asarray(Image.fromarray(validate_rgb(image)).convert('HSV'))
    histograms = []
    for channel in range(3):
        counts, _ = np.histogram(hsv[..., channel], bins=16, range=(0, 256))
        histograms.append(counts / counts.sum())
    return np.concatenate(histograms).astype(np.float32)
