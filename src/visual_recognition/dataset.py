"""Deterministic synthetic dataset and multi-object scene generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

CLASS_NAMES = ("circle", "square", "triangle", "cross")


@dataclass(frozen=True)
class SceneObject:
    """Ground-truth object placed inside a synthetic test scene."""

    label: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)


def _draw_shape(
    canvas: np.ndarray,
    label: str,
    cx: int,
    cy: int,
    radius: int,
    color: Tuple[int, int, int],
    thickness: int = -1,
) -> None:
    if label == "circle":
        cv2.circle(canvas, (cx, cy), radius, color, thickness, lineType=cv2.LINE_AA)
    elif label == "square":
        r = int(radius * 0.88)
        cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r), color, thickness)
    elif label == "triangle":
        pts = np.array(
            [
                [cx, cy - radius],
                [cx - radius, cy + int(radius * 0.8)],
                [cx + radius, cy + int(radius * 0.8)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [pts], color)
    elif label == "cross":
        arm = max(4, int(radius * 0.34))
        cv2.rectangle(canvas, (cx - arm, cy - radius), (cx + arm, cy + radius), color, -1)
        cv2.rectangle(canvas, (cx - radius, cy - arm), (cx + radius, cy + arm), color, -1)
    else:
        raise ValueError(f"Unknown shape class: {label}")


def generate_patch_dataset(
    samples_per_class: int = 45,
    patch_size: int = 64,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate labeled 64x64 grayscale-like BGR patches across 4 shape classes."""
    if samples_per_class < 1:
        raise ValueError(f"samples_per_class must be >= 1, got {samples_per_class}")
    if patch_size < 16:
        raise ValueError(f"patch_size must be >= 16, got {patch_size}")
    rng = np.random.default_rng(seed)
    images: List[np.ndarray] = []
    labels: List[int] = []

    for class_id, name in enumerate(CLASS_NAMES):
        for _ in range(samples_per_class):
            bg_val = int(rng.integers(15, 35))
            img = np.full((patch_size, patch_size, 3), bg_val, dtype=np.uint8)
            jitter_x = int(rng.integers(-4, 5))
            jitter_y = int(rng.integers(-4, 5))
            radius = int(rng.integers(max(4, patch_size // 5), max(6, patch_size // 3)))
            fg = int(rng.integers(200, 250))
            _draw_shape(
                img,
                name,
                patch_size // 2 + jitter_x,
                patch_size // 2 + jitter_y,
                radius,
                (fg, fg, fg),
            )
            noise = rng.normal(0.0, 6.0, img.shape)
            noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            images.append(noisy)
            labels.append(class_id)

    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int64)


def generate_scene(width: int = 480, height: int = 320, seed: int = 7) -> Tuple[np.ndarray, List[SceneObject]]:
    """Render a multi-object synthetic image with non-overlapping ground-truth shapes."""
    if width < 64 or height < 64:
        raise ValueError(f"Scene dimensions must be at least 64x64, got {width}x{height}")
    rng = np.random.default_rng(seed)
    scene = np.full((height, width, 3), 24, dtype=np.uint8)
    base_slots = [(95, 95), (240, 95), (385, 95), (160, 225), (320, 225)]
    sx = width / 480.0
    sy = height / 320.0
    scale = min(sx, sy)
    objects: List[SceneObject] = []

    for idx, (bx, by) in enumerate(base_slots[:4]):
        label = CLASS_NAMES[idx % len(CLASS_NAMES)]
        if width == 480 and height == 320:
            cx, cy = bx, by
            radius = int(rng.integers(26, 34))
            pad = 6
        else:
            cx = max(2, min(width - 3, int(round(bx * sx))))
            cy = max(2, min(height - 3, int(round(by * sy))))
            r_lo = max(3, int(round(26 * scale)))
            r_hi = max(r_lo + 1, int(round(34 * scale)))
            radius = int(rng.integers(r_lo, r_hi))
            pad = max(1, int(round(6 * scale)))
        color = (225, 225, 225)
        _draw_shape(scene, label, cx, cy, radius, color)
        x0 = max(0, cx - radius - pad)
        y0 = max(0, cy - radius - pad)
        x1 = min(width, cx + radius + pad)
        y1 = min(height, cy + radius + pad)
        objects.append(SceneObject(label=label, bbox=(x0, y0, x1 - x0, y1 - y0)))

    noise = rng.normal(0.0, 4.0, scene.shape)
    scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return scene, objects
