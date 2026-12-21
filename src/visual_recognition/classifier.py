"""Supervised shape classifier built on StandardScaler + PCA + LinearSVC."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .dataset import CLASS_NAMES
from .features import extract_feature_vector


class ShapeClassifier:
    """Extracts HOG/shape features and classifies regions into shape categories."""

    def __init__(self, n_components: int = 24, random_state: int = 42) -> None:
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}")
        self.n_components = n_components
        self.random_state = random_state
        self.class_names = CLASS_NAMES
        self.model = self._build_pipeline(n_components)
        self._fitted = False

    def _build_pipeline(self, n_components: int) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=self.random_state)),
                ("svm", LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=self.random_state)),
            ]
        )

    @staticmethod
    def _validate_labels(labels: np.ndarray) -> np.ndarray:
        raw = np.asarray(labels)
        if raw.ndim != 1:
            raise ValueError(f"Labels must be a 1D integer array, got shape {raw.shape}")
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("Labels must contain integer class indices")
        return raw.astype(np.int64, copy=False)

    def fit(self, patches: Sequence[np.ndarray], labels: np.ndarray) -> "ShapeClassifier":
        labels_arr = self._validate_labels(labels)
        if len(patches) == 0:
            raise ValueError("Training patches must be non-empty")
        if len(patches) != len(labels_arr):
            raise ValueError(f"Patches ({len(patches)}) and labels ({len(labels_arr)}) length mismatch")
        if len(np.unique(labels_arr)) < 2:
            raise ValueError("Training labels must contain at least 2 distinct classes")
        if np.any((labels_arr < 0) | (labels_arr >= len(self.class_names))):
            raise ValueError("Label index out of range for CLASS_NAMES")

        feats = np.stack([extract_feature_vector(p) for p in patches], axis=0)
        eff_components = min(self.n_components, feats.shape[0], feats.shape[1])
        self.model = self._build_pipeline(eff_components)
        self.model.fit(feats, labels_arr)
        self._fitted = True
        return self

    def predict_patch(self, patch: np.ndarray) -> Tuple[str, float]:
        if not self._fitted:
            raise RuntimeError("ShapeClassifier must be fitted before calling predict_patch")
        feat = extract_feature_vector(patch).reshape(1, -1)
        class_idx = int(self.model.predict(feat)[0])
        margins = self.model.decision_function(feat).reshape(-1)
        margin = abs(float(margins[0])) if margins.size == 1 else float(np.max(margins))
        confidence = float(1.0 / (1.0 + np.exp(-np.clip(margin, -40.0, 40.0))))
        return self.class_names[class_idx], confidence

    def evaluate(self, patches: Sequence[np.ndarray], labels: np.ndarray) -> float:
        if not self._fitted:
            raise RuntimeError("ShapeClassifier must be fitted before calling evaluate")
        labels_arr = self._validate_labels(labels)
        if len(patches) == 0:
            raise ValueError("Evaluation patches must be non-empty")
        if len(patches) != len(labels_arr):
            raise ValueError(f"Patches ({len(patches)}) and labels ({len(labels_arr)}) length mismatch")
        feats = np.stack([extract_feature_vector(p) for p in patches], axis=0)
        preds = self.model.predict(feats)
        return float(np.mean(preds == labels_arr))
