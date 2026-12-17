"""Region proposal detection via Otsu/adaptive thresholding, morphology, contours, and NMS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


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
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = (aw * ah) + (bw * bh) - inter
    return float(inter) / float(union) if union > 0 else 0.0


def non_max_suppression(boxes: List[BoundingBox], iou_threshold: float = 0.4) -> List[BoundingBox]:
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: List[BoundingBox] = []
    for cand in ordered:
        c_tup = (cand.x, cand.y, cand.w, cand.h)
        if all(compute_iou(c_tup, (k.x, k.y, k.w, k.h)) < iou_threshold for k in kept):
            kept.append(cand)
    return kept


def detect_candidates(
    image: np.ndarray,
    min_area: int = 300,
    pad: int = 6,
) -> List[BoundingBox]:
    """Propose candidate object bounding boxes from foreground contours."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = gray.shape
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
