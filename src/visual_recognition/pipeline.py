"""End-to-end object detection + classification pipeline with annotated visualization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .classifier import ShapeClassifier
from .detector import BoundingBox, detect_candidates
from .features import to_grayscale_uint8


@dataclass(frozen=True)
class RecognitionResult:
    """Detected object bounding box paired with predicted class label and score."""

    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]


class RecognitionPipeline:
    """Combines contour region proposals with a fitted ShapeClassifier."""

    def __init__(self, classifier: ShapeClassifier) -> None:
        self.classifier = classifier

    def detect_and_classify(self, scene: np.ndarray) -> List[RecognitionResult]:
        _ = to_grayscale_uint8(scene)
        boxes: List[BoundingBox] = detect_candidates(scene)
        if not boxes:
            return []
        results: List[RecognitionResult] = []
        h_img, w_img = scene.shape[:2]
        bg_val = int(np.median(scene))
        for box in boxes:
            side = max(box.w, box.h)
            margin = max(6, int(round(side * 0.25)))
            cx = box.x + box.w // 2
            cy = box.y + box.h // 2
            half = side // 2 + margin
            patch = np.full(
                (2 * half, 2 * half, scene.shape[2]) if scene.ndim == 3 else (2 * half, 2 * half),
                bg_val,
                dtype=scene.dtype,
            )
            sx0, sy0 = max(0, cx - half), max(0, cy - half)
            sx1, sy1 = min(w_img, cx + half), min(h_img, cy + half)
            dx0, dy0 = sx0 - (cx - half), sy0 - (cy - half)
            patch[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = scene[sy0:sy1, sx0:sx1]
            if patch.size == 0:
                continue
            label, conf = self.classifier.predict_patch(patch)
            results.append(RecognitionResult(label=label, confidence=conf, bbox=(box.x, box.y, box.w, box.h)))
        return results

    def annotate(self, scene: np.ndarray, results: List[RecognitionResult]) -> np.ndarray:
        gray = to_grayscale_uint8(scene)
        if scene.ndim == 2 or (scene.ndim == 3 and scene.shape[2] == 1):
            canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif scene.ndim == 3 and scene.shape[2] == 3:
            canvas = np.clip(scene, 0, 255).astype(np.uint8).copy()
        elif scene.ndim == 3 and scene.shape[2] == 4:
            bgra = np.clip(scene, 0, 255).astype(np.uint8)
            canvas = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        else:
            raise ValueError(f"Unsupported image shape for annotation: {scene.shape}")
        for res in results:
            x, y, w, h = res.bbox
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (80, 220, 120), 2)
            text = f"{res.label} ({res.confidence:.2f})"
            cv2.putText(
                canvas,
                text,
                (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (80, 220, 120),
                1,
                cv2.LINE_AA,
            )
        return canvas
