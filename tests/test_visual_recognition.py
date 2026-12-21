"""Granular unit, invariance, edge-case, accuracy, IoU/NMS, and CLI tests for visual_recognition."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visual_recognition import (
    BoundingBox,
    CLASS_NAMES,
    RecognitionPipeline,
    RecognitionResult,
    ShapeClassifier,
    compute_iou,
    detect_candidates,
    extract_feature_vector,
    extract_hog,
    generate_patch_dataset,
    generate_scene,
    non_max_suppression,
)
from visual_recognition.cli import main as cli_main
from visual_recognition.features import extract_shape_stats


class TestFeaturesAndGeometry(unittest.TestCase):
    def test_hog_descriptor_dimensions_norm_and_brightness_contrast_invariance(self) -> None:
        base = np.full((64, 64), 30, dtype=np.uint8)
        cv2.circle(base, (32, 32), 18, 120, -1)

        hog_base = extract_hog(base, cell_size=8, bins=9)
        self.assertEqual(hog_base.shape, (576,))
        self.assertEqual(hog_base.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(hog_base)))
        self.assertAlmostEqual(float(np.linalg.norm(hog_base)), 1.0, places=4)

        # Additive uniform brightness offset (+40) leaves gradients and HOG identical
        bright = np.clip(base.astype(np.int32) + 40, 0, 255).astype(np.uint8)
        hog_bright = extract_hog(bright)
        np.testing.assert_allclose(hog_base, hog_bright, atol=1e-4)

        # Multiplicative contrast scaling (2x) is normalized out by L2 normalization
        scaled = np.clip((base.astype(np.float32) - 30.0) * 2.0 + 30.0, 0, 255).astype(np.uint8)
        hog_scaled = extract_hog(scaled)
        np.testing.assert_allclose(hog_base, hog_scaled, atol=1e-3)

        # Blank frame produces exact zero vector
        blank = np.full((64, 64), 128, dtype=np.uint8)
        hog_blank = extract_hog(blank)
        np.testing.assert_array_equal(hog_blank, np.zeros(576, dtype=np.float32))

        # Parameter and input validation
        with self.assertRaises(ValueError):
            extract_hog(base, cell_size=7)
        with self.assertRaises(ValueError):
            extract_hog(base, bins=0)
        with self.assertRaises(ValueError):
            extract_hog(np.empty((0, 0), dtype=np.uint8))
        with self.assertRaises(ValueError):
            extract_hog(np.full((16, 16), np.nan, dtype=np.float32))

    def test_shape_stats_and_features_on_empty_noisy_tiny_and_multichannel_frames(self) -> None:
        # Uniform black and white frames -> finite zero stats
        for fill in (0, 255):
            stats = extract_shape_stats(np.full((64, 64), fill, dtype=np.uint8))
            self.assertEqual(stats.shape, (11,))
            np.testing.assert_array_equal(stats, np.zeros(11, dtype=np.float32))

        # Tiny frames (1x1, 2x2, 4x4) and float32 / BGRA inputs never crash OpenCV
        for shape in ((1, 1), (2, 2), (4, 4), (16, 16, 1), (16, 16, 4)):
            arr = np.zeros(shape, dtype=np.uint8)
            arr[0, 0] = 200
            feat = extract_feature_vector(arr)
            self.assertEqual(feat.shape, (587,))
            self.assertTrue(np.all(np.isfinite(feat)))

        float_patch = np.linspace(0.0, 255.0, 64 * 64, dtype=np.float32).reshape(64, 64)
        feat_float = extract_feature_vector(float_patch)
        self.assertEqual(feat_float.shape, (587,))
        self.assertTrue(np.all(np.isfinite(feat_float)))

        # Geometric discriminability: circle has higher circularity (index 2) than cross
        circle = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(circle, (32, 32), 20, 255, -1)
        cross = np.zeros((64, 64), dtype=np.uint8)
        cv2.rectangle(cross, (26, 12), (38, 52), 255, -1)
        cv2.rectangle(cross, (12, 26), (52, 38), 255, -1)
        self.assertGreater(extract_shape_stats(circle)[2], extract_shape_stats(cross)[2])

        # Unsupported 2-channel array rejected
        with self.assertRaises(ValueError):
            extract_feature_vector(np.zeros((16, 16, 2), dtype=np.uint8))


class TestDetectorAndNMS(unittest.TestCase):
    def test_iou_and_nms_edge_cases(self) -> None:
        self.assertAlmostEqual(compute_iou((10, 10, 20, 20), (10, 10, 20, 20)), 1.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (10, 0, 10, 10)), 0.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (5, 0, 10, 10)), 50.0 / 150.0, places=6)
        # Degenerate zero or negative dimensions return 0.0 safely
        self.assertEqual(compute_iou((0, 0, 0, 10), (0, 0, 10, 10)), 0.0)
        self.assertEqual(compute_iou((0, 0, -5, 10), (0, 0, 10, 10)), 0.0)

        self.assertEqual(non_max_suppression([]), [])
        b_high = BoundingBox(10, 10, 40, 40, score=0.95)
        b_dup = BoundingBox(12, 12, 40, 40, score=0.70)
        b_disjoint = BoundingBox(100, 100, 30, 30, score=0.80)
        kept = non_max_suppression([b_dup, b_disjoint, b_high], iou_threshold=0.4)
        self.assertEqual(kept, [b_high, b_disjoint])

        # At iou_threshold=0.0, disjoint boxes (iou=0.0) are preserved while overlapping boxes are suppressed
        kept_zero = non_max_suppression([b_high, b_dup, b_disjoint], iou_threshold=0.0)
        self.assertEqual(kept_zero, [b_high, b_disjoint])

        with self.assertRaises(ValueError):
            non_max_suppression([b_high], iou_threshold=1.5)
        with self.assertRaises(ValueError):
            non_max_suppression([b_high], iou_threshold=-0.1)

    def test_detect_candidates_rejects_empty_uniform_noisy_and_tiny_frames(self) -> None:
        # Uniform blank frames -> 0 false positives
        self.assertEqual(detect_candidates(np.zeros((120, 160, 3), dtype=np.uint8)), [])
        self.assertEqual(detect_candidates(np.full((120, 160, 3), 255, dtype=np.uint8)), [])

        # Gaussian-noisy empty background -> 0 false positives (Otsu noise guard)
        rng = np.random.default_rng(123)
        noisy_bg = np.clip(24.0 + rng.normal(0.0, 5.0, (200, 240, 3)), 0, 255).astype(np.uint8)
        self.assertEqual(detect_candidates(noisy_bg), [])

        # Tiny frame -> 0 proposals without crash
        self.assertEqual(detect_candidates(np.zeros((2, 2), dtype=np.uint8)), [])

        # Invalid arguments rejected
        with self.assertRaises(ValueError):
            detect_candidates(noisy_bg, min_area=-1)
        with self.assertRaises(ValueError):
            detect_candidates(np.empty((0, 0), dtype=np.uint8))


class TestClassifierPipelineAndCLI(unittest.TestCase):
    def test_classifier_accuracy_determinism_small_pca_and_guards(self) -> None:
        x_train, y_train = generate_patch_dataset(samples_per_class=45, seed=42)
        x_test, y_test = generate_patch_dataset(samples_per_class=25, seed=99)

        clf1 = ShapeClassifier(n_components=24, random_state=42).fit(x_train, y_train)
        clf2 = ShapeClassifier(n_components=24, random_state=42).fit(x_train, y_train)
        acc1 = clf1.evaluate(x_test, y_test)
        acc2 = clf2.evaluate(x_test, y_test)
        self.assertGreaterEqual(acc1, 0.92, f"Expected >= 92% accuracy, got {acc1:.3f}")
        self.assertEqual(acc1, acc2)

        # Predict confidence bounds
        label, conf = clf1.predict_patch(x_test[0])
        self.assertIn(label, CLASS_NAMES)
        self.assertGreater(conf, 0.0)
        self.assertLess(conf, 1.0)

        # Degenerate blank patch still yields finite bounded prediction without crashing
        z_label, z_conf = clf1.predict_patch(np.zeros((16, 16), dtype=np.uint8))
        self.assertIn(z_label, CLASS_NAMES)
        self.assertTrue(0.0 < z_conf < 1.0)

        # Small dataset (< default n_components=24) clamps PCA automatically without error
        x_small, y_small = generate_patch_dataset(samples_per_class=3, seed=7)
        clf_small = ShapeClassifier(n_components=24, random_state=42).fit(x_small, y_small)
        s_label, s_conf = clf_small.predict_patch(x_small[0])
        self.assertIn(s_label, CLASS_NAMES)
        self.assertTrue(0.0 < s_conf < 1.0)

        # Binary subset (2 classes) handled cleanly in decision_function
        mask_bin = y_small < 2
        clf_bin = ShapeClassifier(n_components=4).fit(x_small[mask_bin], y_small[mask_bin])
        b_label, b_conf = clf_bin.predict_patch(x_small[0])
        self.assertIn(b_label, CLASS_NAMES[:2])
        self.assertTrue(0.0 < b_conf < 1.0)

        # Unfitted and degenerate input guards
        unfitted = ShapeClassifier()
        with self.assertRaises(RuntimeError):
            unfitted.predict_patch(x_test[0])
        with self.assertRaises(RuntimeError):
            unfitted.evaluate(x_test, y_test)
        with self.assertRaises(ValueError):
            ShapeClassifier(n_components=0)
        with self.assertRaises(ValueError):
            unfitted.fit([], np.array([], dtype=np.int64))
        with self.assertRaises(ValueError):
            unfitted.fit(x_small[:3], np.zeros(3, dtype=np.int64))  # single class
        with self.assertRaises(ValueError):
            unfitted.fit(x_small[:4], y_small[:2])  # length mismatch

    def test_multi_object_detection_iou_empty_scene_and_grayscale_annotation(self) -> None:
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

        # Empty scene produces 0 results cleanly
        empty_scene = np.full((240, 320, 3), 24, dtype=np.uint8)
        self.assertEqual(pipeline.detect_and_classify(empty_scene), [])

        # Grayscale scene annotation promotes cleanly to 3-channel BGR uint8
        gray_scene = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
        annotated = pipeline.annotate(gray_scene, predictions)
        self.assertEqual(annotated.shape, (scene.shape[0], scene.shape[1], 3))
        self.assertEqual(annotated.dtype, np.uint8)

    def test_cli_writes_valid_png_and_rejects_invalid_args(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "out.png"
            proc = subprocess.run(
                [sys.executable, "-m", "visual_recognition.cli", "--out", str(out_png)],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(root / "src")},
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_png.is_file())
            self.assertEqual(out_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertIn("Test accuracy:", proc.stdout)

            # Unsupported extension returns clean exit code 1
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_bad_ext = cli_main(["--out", str(Path(tmp) / "out.xyz")])
            self.assertEqual(rc_bad_ext, 1)
            self.assertIn("error:", err_buf.getvalue())

            # Invalid sample count returns clean exit code 1
            err_buf2 = io.StringIO()
            with redirect_stderr(err_buf2):
                rc_bad_samples = cli_main(["--out", str(out_png), "--samples", "0"])
            self.assertEqual(rc_bad_samples, 1)
            self.assertIn("error:", err_buf2.getvalue())


    def test_small_scene_bboxes_2d_label_rejection_and_multichannel_annotation(self) -> None:
        # Small valid scene dimensions must scale slots cleanly with strictly positive in-bounds bboxes
        for w, h in ((64, 64), (160, 120), (480, 320)):
            scene, objects = generate_scene(width=w, height=h, seed=7)
            self.assertEqual(scene.shape, (h, w, 3))
            self.assertEqual(len(objects), 4)
            for obj in objects:
                x, y, bw, bh = obj.bbox
                self.assertGreater(bw, 0)
                self.assertGreater(bh, 0)
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(x + bw, w)
                self.assertLessEqual(y + bh, h)

        # 2D (N, 1) and float labels must raise ValueError cleanly in fit() and evaluate()
        x_tr, y_tr = generate_patch_dataset(samples_per_class=6, seed=1)
        clf = ShapeClassifier(n_components=8)
        with self.assertRaises(ValueError):
            clf.fit(x_tr, y_tr.reshape(-1, 1))
        with self.assertRaises(ValueError):
            clf.fit(x_tr, y_tr.astype(np.float32))
        clf.fit(x_tr, y_tr)
        with self.assertRaises(ValueError):
            clf.evaluate(x_tr, y_tr.reshape(-1, 1))

        # annotate() normalizes 1-channel and 4-channel scenes to opaque (H, W, 3) BGR and rejects NaN
        pipe = RecognitionPipeline(clf)
        res = [RecognitionResult(label="circle", confidence=0.95, bbox=(10, 10, 20, 20))]

        ann_1ch = pipe.annotate(np.full((64, 64, 1), 24, dtype=np.uint8), res)
        self.assertEqual(ann_1ch.shape, (64, 64, 3))
        self.assertEqual(ann_1ch.dtype, np.uint8)

        ann_4ch = pipe.annotate(np.full((64, 64, 4), 255, dtype=np.uint8), res)
        self.assertEqual(ann_4ch.shape, (64, 64, 3))
        self.assertEqual(tuple(int(v) for v in ann_4ch[10, 15]), (80, 220, 120))

        with self.assertRaises(ValueError):
            pipe.annotate(np.full((64, 64, 3), np.nan, dtype=np.float32), res)


if __name__ == "__main__":
    unittest.main()
