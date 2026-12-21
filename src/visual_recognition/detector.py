"""Region proposal detection via Otsu thresholding, morphology, contours, and NMS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .features import to_grayscale_uint8


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned candidate bounding box (x, y, w, h) with proposal confidence."""

    x: int
    y: int
    w: int
    h: int
    score: float

    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)


def compute_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = (aw * ah) + (bw * bh) - inter
    return float(inter) / float(union) if union > 0 else 0.0


def non_max_suppression(boxes: List[BoundingBox], iou_threshold: float = 0.4) -> List[BoundingBox]:
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: List[BoundingBox] = []
    for cand in ordered:
        c_tup = (cand.x, cand.y, cand.w, cand.h)
        if all(compute_iou(c_tup, (k.x, k.y, k.w, k.h)) <= iou_threshold for k in kept):
            kept.append(cand)
    return kept


def detect_candidates(
    image: np.ndarray,
    min_area: int = 300,
    pad: int = 6,
    min_contrast: int = 35,
) -> List[BoundingBox]:
    """Propose candidate object bounding boxes from foreground contours."""
    if min_area < 0 or pad < 0 or min_contrast < 0:
        raise ValueError("min_area, pad, and min_contrast must be non-negative")
    gray = to_grayscale_uint8(image)
    h_img, w_img = gray.shape
    if h_img < 3 or w_img < 3:
        return []

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if int(blurred.max()) - int(blurred.min()) < min_contrast:
        return []

    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    proposals: List[BoundingBox] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w_img, x + w + pad)
        y1 = min(h_img, y + h + pad)
        proposals.append(BoundingBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0, score=area))

    return non_max_suppression(proposals, iou_threshold=0.4)
