"""Tests verifying HOG+SVM shape classification accuracy, contour detection IoU, and PNG export."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visual_recognition import (
    RecognitionPipeline,
    ShapeClassifier,
    compute_iou,
    generate_patch_dataset,
    generate_scene,
)


class TestVisualRecognition(unittest.TestCase):
    def test_heldout_classification_accuracy_above_92_percent(self) -> None:
        x_train, y_train = generate_patch_dataset(samples_per_class=45, seed=42)
        x_test, y_test = generate_patch_dataset(samples_per_class=25, seed=99)

        clf = ShapeClassifier().fit(x_train, y_train)
        accuracy = clf.evaluate(x_test, y_test)
        self.assertGreaterEqual(accuracy, 0.92, f"Expected >= 92% accuracy, got {accuracy:.3f}")

    def test_multi_object_detection_and_iou(self) -> None:
        x_train, y_train = generate_patch_dataset(samples_per_class=45, seed=42)
        clf = ShapeClassifier().fit(x_train, y_train)
        scene, ground_truth = generate_scene(seed=7)

        pipeline = RecognitionPipeline(clf)
        predictions = pipeline.detect_and_classify(scene)
        self.assertEqual(len(predictions), len(ground_truth))

        matched = 0
        for gt in ground_truth:
            best_iou = max(compute_iou(gt.bbox, pred.bbox) for pred in predictions)
            best_pred = max(predictions, key=lambda p: compute_iou(gt.bbox, p.bbox))
            self.assertGreaterEqual(best_iou, 0.70, f"Low IoU {best_iou:.2f} for {gt.label}")
            if best_pred.label == gt.label:
                matched += 1
        self.assertGreaterEqual(matched, 3)

    def test_cli_writes_valid_png(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "out.png"
            proc = subprocess.run(
                [sys.executable, "-m", "visual_recognition.cli", "--out", str(out_png)],
                cwd=root,
                env={"PYTHONPATH": str(root / "src")},
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_png.is_file())
            self.assertEqual(out_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
