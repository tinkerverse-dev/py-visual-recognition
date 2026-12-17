"""Offline classical computer vision detection and recognition package."""

from .classifier import ShapeClassifier
from .dataset import CLASS_NAMES, SceneObject, generate_patch_dataset, generate_scene
from .detector import BoundingBox, compute_iou, detect_candidates, non_max_suppression
from .features import extract_feature_vector, extract_hog
from .pipeline import RecognitionPipeline, RecognitionResult

__all__ = [
    "BoundingBox",
    "CLASS_NAMES",
    "RecognitionPipeline",
    "RecognitionResult",
    "SceneObject",
    "ShapeClassifier",
    "compute_iou",
    "detect_candidates",
    "extract_feature_vector",
    "extract_hog",
    "generate_patch_dataset",
    "generate_scene",
    "non_max_suppression",
]
