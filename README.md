# py-visual-recognition

A modular computer vision pipeline in Python 3.11 using OpenCV, NumPy, and scikit-learn to detect geometric objects in noisy scenes and classify cropped regions using Histogram of Oriented Gradients (HOG) and shape features.

Everything runs offline without downloading pretrained weights or external image datasets. Synthetic training patches and multi-object scenes are generated deterministically, making the entire workflow reproducible in headless CI environments.

## Architecture

```text
src/visual_recognition/
|-- dataset.py     # Deterministic 4-class patch and multi-object scene generator
|-- features.py    # Pure-NumPy/OpenCV HOG descriptor + Hu moments + contour geometry
|-- detector.py    # Adaptive thresholding, morphological cleanup, contour proposals, and NMS
|-- classifier.py  # StandardScaler -> PCA -> LinearSVC classifier with accuracy metrics
|-- pipeline.py    # End-to-end training, scene detection, and bounding-box annotation
`-- cli.py         # CLI demo that trains, evaluates, and exports an annotated PNG scene
```

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run the CLI demo to train the classifier and render an annotated detection image:

```bash
PYTHONPATH=src python -m visual_recognition.cli --out /tmp/recognized.png
```

## Scope Boundaries

Feature extraction pairs a hand-written gradient-histogram descriptor with OpenCV contour moments and scikit-learn's `LinearSVC` rather than deep CNN backbones. That keeps training sub-second on CPU while clearly separating region proposal (`detector.py`), feature engineering (`features.py`), and supervised classification (`classifier.py`).

## License

MIT License. See [LICENSE](LICENSE).
