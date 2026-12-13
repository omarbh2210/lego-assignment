# Assignment 3: LEGO Assembly Recognition

## Overview
Side-view LEGO assembly state classification and build-sequence verification running entirely on a **Raspberry Pi 4** with **Camera Module 3**. Still images are captured on SSH command, segmented against a CIELAB reference background, represented using 33 geometric, gap-valley, color, and edge features, and classified with standardized **k-NN ($k = 3$)** (**100.00% test accuracy**, `25/25`). A finite-state machine on top of the classifier enforces step-by-step assembly (`stage1 -> stage2 -> stage3`) and rejects `invalid` builds.

- **Platform:** Raspberry Pi 4 + Camera Module 3 (+ optional Sense HAT LED status indicator)
- **Assembly States (5):**
  - `empty`: Clear A3 backdrop (resets sequence progress)
  - `stage1`: Base brick placed on the stage
  - `stage2`: Second brick stacked vertically on top of the base brick
  - `stage3`: Third brick placed flush beside the base brick (completes sequence)
  - `invalid`: Near-miss build with a 1-stud horizontal gap between bricks (rejected without losing progress)
- **Target Build Sequence:** `stage1 -> stage2 -> stage3`
- **Camera & Backdrop:** Fixed LEGO side-view mount at 20–30 cm distance, `640×480` RGB stills (flipped 180° in software), locked exposure/AWB/autofocus, and a plain A3 paper backdrop
- **Dataset:** 75 rebuilt still images collected in separate sessions (10 training and 5 unseen test images per state)

## Folder Structure
```text
lego_assignment/
├── probe_camera.py          # Checks camera framing, focus, 180° orientation, and capture latency
├── capture_dataset.py       # Session-split still image recorder with locked camera controls
├── data/
│   ├── train/               # 50 training images (10 per state, rebuilt between shots)
│   └── test/                # 25 test images (5 per state, separate build session)
├── src/
│   ├── features.py          # CIELAB background subtraction, morphology, and 33-feature extractor
│   ├── train.py             # StandardScaler + k-NN/SVM/RF evaluation, confusion matrix, model export
│   └── live_demo.py         # SSH capture, inference, timing, Sense HAT LED, and sequence state machine
├── models/
│   └── model_bundle.joblib  # Saved k-NN (k=3) pipeline, CIELAB reference background, and metadata
├── report/
│   ├── confusion_matrix.png
│   └── assignment3_report.pdf
├── requirements.txt
└── README.md
```

## Setup & Installation
Run on the Raspberry Pi over SSH inside `~/lego_assignment`:
```bash
pip install -r requirements.txt
```

## How to Run

### 1. Probe Camera Framing & Latency
Capture a test frame (`test_frame.jpg`) to verify side-view alignment, plain backdrop coverage, and focus:
```bash
python3 probe_camera.py
```

### 2. Record Training & Test Datasets
Capture rebuilt still images with a 5-second countdown and locked exposure/AWB/focus:
```bash
python3 capture_dataset.py <train|test> <state> [num_shots]
```
Example:
```bash
python3 capture_dataset.py train stage1 10
python3 capture_dataset.py test stage1 5
```

### 3. Train & Evaluate Classifier
Extract the 33 features from `data/train/` and `data/test/`, evaluate **k-NN ($k = 3$)**, **SVM (RBF)**, and **Random Forest** on the unseen test session, print the confusion matrix and timing, and export `models/model_bundle.joblib`:
```bash
python3 src/train.py
```

### 4. Run Live Assembly Sequence Detection (over SSH)
Interactive mode (calibrates live `empty` background on startup, then captures and classifies each time you press `ENTER`):
```bash
python3 src/live_demo.py
```
Single-shot CLI mode (captures one still image per command while persisting sequence progress):
```bash
python3 src/live_demo.py --once
python3 src/live_demo.py --reset
```