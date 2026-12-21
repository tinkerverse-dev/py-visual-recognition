"""CLI demo for training the shape classifier, detecting objects, and saving PNG output."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import cv2

from .classifier import ShapeClassifier
from .dataset import generate_patch_dataset, generate_scene
from .pipeline import RecognitionPipeline


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline visual recognition demo")
    parser.add_argument("--out", default="recognized_scene.png", help="Path for annotated output PNG")
    parser.add_argument("--samples", type=int, default=45, help="Training samples per shape class")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for scene generation")
    args = parser.parse_args(argv)

    try:
        x_train, y_train = generate_patch_dataset(samples_per_class=args.samples, seed=42)
        x_test, y_test = generate_patch_dataset(samples_per_class=20, seed=101)

        clf = ShapeClassifier().fit(x_train, y_train)
        acc = clf.evaluate(x_test, y_test)

        scene, _ = generate_scene(seed=args.seed)
        pipeline = RecognitionPipeline(clf)
        preds = pipeline.detect_and_classify(scene)
        annotated = pipeline.annotate(scene, preds)

        out_path = Path(args.out)
        if out_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            raise ValueError(f"Unsupported output image extension: {out_path.suffix!r}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), annotated):
            raise OSError(f"Failed to write annotated image to {out_path}")
        print(f"Test accuracy: {acc * 100:.1f}% | Detected objects: {len(preds)} | Wrote: {out_path}")
        return 0
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
