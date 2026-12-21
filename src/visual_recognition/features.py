"""Feature engineering combining Histogram of Oriented Gradients (HOG) and shape moments."""

from __future__ import annotations

import math

import cv2
import numpy as np


def to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """Validate and normalize a 2D/3D image array into a 2D uint8 grayscale array."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image must be a non-empty numpy ndarray")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0]
        elif channels == 3:
            if image.dtype != np.uint8:
                if not np.all(np.isfinite(image)):
                    raise ValueError("Image contains non-finite values")
                image = np.clip(image, 0, 255).astype(np.uint8)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            if image.dtype != np.uint8:
                if not np.all(np.isfinite(image)):
                    raise ValueError("Image contains non-finite values")
                image = np.clip(image, 0, 255).astype(np.uint8)
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got ndim={image.ndim}")

    if gray.shape[0] == 0 or gray.shape[1] == 0:
        raise ValueError("Image height and width must be positive")
    if gray.dtype != np.uint8:
        if not np.all(np.isfinite(gray)):
            raise ValueError("Image contains non-finite values")
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def extract_hog(gray_patch: np.ndarray, cell_size: int = 8, bins: int = 9) -> np.ndarray:
    """Compute L2-normalized cell Histogram of Oriented Gradients over a resized 64x64 patch."""
    if cell_size <= 0 or 64 % cell_size != 0:
        raise ValueError(f"cell_size must be a positive divisor of 64, got {cell_size}")
    if bins <= 0:
        raise ValueError(f"bins must be positive, got {bins}")
    gray = to_grayscale_uint8(gray_patch)
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0

    bin_width = 180.0 / bins
    h, w = resized.shape
    rows, cols = h // cell_size, w // cell_size
    hist = np.zeros((rows, cols, bins), dtype=np.float32)

    for r in range(rows):
        for c in range(cols):
            m_cell = mag[r * cell_size : (r + 1) * cell_size, c * cell_size : (c + 1) * cell_size]
            a_cell = ang[r * cell_size : (r + 1) * cell_size, c * cell_size : (c + 1) * cell_size]
            b_idx = np.clip((a_cell / bin_width).astype(np.int32), 0, bins - 1)
            for b in range(bins):
                hist[r, c, b] = float(np.sum(m_cell[b_idx == b]))

    vec = hist.reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / (norm + 1e-6)).astype(np.float32)


def extract_shape_stats(gray_patch: np.ndarray) -> np.ndarray:
    """Extract geometric solidity, aspect ratio, circularity, and log Hu moments."""
    gray = to_grayscale_uint8(gray_patch)
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    if int(resized.max()) == int(resized.min()):
        return np.zeros(11, dtype=np.float32)
    _, thresh = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return np.zeros(11, dtype=np.float32)

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    x, y, bw, bh = cv2.boundingRect(cnt)
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull)) + 1e-6

    extent = area / float(max(1, bw * bh))
    solidity = area / hull_area
    circularity = (4.0 * math.pi * area) / ((perim * perim) + 1e-6)
    approx_vertices = float(len(cv2.approxPolyDP(cnt, 0.03 * perim, True))) / 12.0

    hu = cv2.HuMoments(cv2.moments(cnt)).reshape(-1)
    hu_log = np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    stats = np.array([extent, solidity, circularity, approx_vertices], dtype=np.float32)
    return np.concatenate([stats, hu_log.astype(np.float32)])


def extract_feature_vector(image: np.ndarray) -> np.ndarray:
    """Convert an RGB/BGR or grayscale image patch into a 1D feature vector."""
    gray = to_grayscale_uint8(image)
    return np.concatenate([extract_hog(gray), extract_shape_stats(gray)])
