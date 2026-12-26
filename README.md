# py-visual-recognition

[![CI](https://github.com/tinkerverse-dev/py-visual-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/tinkerverse-dev/py-visual-recognition/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A modular classical computer vision pipeline in Python 3.11 using OpenCV, NumPy, and scikit-learn to detect geometric objects in noisy scenes and classify cropped regions with Histogram of Oriented Gradients (HOG) and shape moments.

All datasets and multi-object scenes are synthesized deterministically offline without downloading pretrained weights or external corpora, so training, evaluation, and annotated PNG export run reproducibly in headless CI.

## Architecture

```text
Input Scene (BGR / Grayscale)
         |
         v
+-----------------------------------------------------+
| detector.py: GaussianBlur -> Contrast Guard         |
|   -> Otsu Threshold -> Morph Open/Close             |
|   -> External Contours -> NMS (IoU <= 0.4)          |
+-----------------------------------------------------+
         |  Candidate Bounding Boxes (x, y, w, h)
         v
+-----------------------------------------------------+
| pipeline.py: Padded Square ROI Crop around Center   |
+-----------------------------------------------------+
         |  64x64 Normalized Patch
         v
+-----------------------------------------------------+
| features.py:                                        |
|   8x8 Cell Sobel HOG (9 bins -> 576-D, L2 norm)     |
|   + Extent, Solidity, Circularity, Poly, Log Hu (11)|
+-----------------------------------------------------+
         |  587-D Feature Vector
         v
+-----------------------------------------------------+
| classifier.py: StandardScaler -> PCA -> LinearSVC   |
+-----------------------------------------------------+
         |  (label, sigmoid margin confidence)
         v
Annotated BGR PNG Output
```

```text
src/visual_recognition/
|-- dataset.py     # Deterministic 4-class patch and multi-object scene generator
|-- features.py    # Grayscale/dtype sanitizer, HOG descriptor, and Hu/contour geometry
|-- detector.py    # Contrast-guarded Otsu proposals, morphology, IoU, and NMS
|-- classifier.py  # StandardScaler -> PCA (auto-clamped) -> LinearSVC classifier
|-- pipeline.py    # End-to-end ROI cropping, classification, and BGR annotation
`-- cli.py         # CLI demo that trains, evaluates, and exports an annotated PNG scene
```

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v
```

Run the CLI demo to train the classifier and render an annotated detection image:

```bash
PYTHONPATH=src python -m visual_recognition.cli --out /tmp/recognized.png
```

Sample output:

```text
Test accuracy: 97.5% | Detected objects: 4 | Wrote: /tmp/recognized.png
```

## Design Trade-Offs and Scope

- **Classical features over deep CNNs**: Combining hand-written Sobel HOG descriptors with contour solidity, circularity, and log Hu moments trained via `StandardScaler -> PCA -> LinearSVC` keeps CPU training sub-second and makes every invariance property (brightness shift, contrast scaling, IoU/NMS overlap) directly testable.
- **Contrast-guarded Otsu proposals**: Because Otsu thresholding always splits a unimodal noise histogram, `detect_candidates` enforces a minimum blurred contrast floor before thresholding so uniform or Gaussian-noisy empty frames yield zero false positives.
- **Synthetic offline benchmark**: The pipeline focuses on clean separation of region proposal, feature extraction, and supervised classification rather than natural-image object detection benchmarks like COCO.

## License

MIT License. See [LICENSE](LICENSE).
