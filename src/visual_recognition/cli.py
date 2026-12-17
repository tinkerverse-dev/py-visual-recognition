"""CLI demo for training the shape classifier, detecting objects, and saving PNG output."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .classifier import ShapeClassifier
from .dataset import generate_patch_dataset, generate_scene
from .pipeline import RecognitionPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline visual recognition demo")
    parser.add_argument("--out", default="recognized_scene.png", help="Path for annotated output PNG")
    args = parser.parse_args()

    x_train, y_train = generate_patch_dataset(samples_per_class=45, seed=42)
    x_test, y_test = generate_patch_dataset(samples_per_class=20, seed=101)

    clf = ShapeClassifier().fit(x_train, y_train)
    acc = clf.evaluate(x_test, y_test)

    scene, _ = generate_scene(seed=7)
    pipeline = RecognitionPipeline(clf)
    preds = pipeline.detect_and_classify(scene)
    annotated = pipeline.annotate(scene, preds)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), annotated)
    print(f"Test accuracy: {acc * 100:.1f}% | Detected objects: {len(preds)} | Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
