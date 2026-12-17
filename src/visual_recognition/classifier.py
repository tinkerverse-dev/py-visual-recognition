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
        self.class_names = CLASS_NAMES
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=random_state)),
                ("svm", LinearSVC(C=1.0, max_iter=5000, random_state=random_state)),
            ]
        )
        self._fitted = False

    def fit(self, patches: np.ndarray, labels: np.ndarray) -> "ShapeClassifier":
        feats = np.stack([extract_feature_vector(p) for p in patches], axis=0)
        self.model.fit(feats, labels)
        self._fitted = True
        return self

    def predict_patch(self, patch: np.ndarray) -> Tuple[str, float]:
        if not self._fitted:
            raise RuntimeError("ShapeClassifier must be fitted before calling predict_patch")
        feat = extract_feature_vector(patch).reshape(1, -1)
        class_idx = int(self.model.predict(feat)[0])
        margins = self.model.decision_function(feat).reshape(-1)
        confidence = float(1.0 / (1.0 + np.exp(-np.max(margins))))
        return self.class_names[class_idx], confidence

    def evaluate(self, patches: Sequence[np.ndarray], labels: np.ndarray) -> float:
        feats = np.stack([extract_feature_vector(p) for p in patches], axis=0)
        preds = self.model.predict(feats)
        return float(np.mean(preds == labels))
