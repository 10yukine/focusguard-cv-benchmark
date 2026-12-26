# FocusGuard CV Benchmark

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-5C3EE8?logo=opencv&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-156789)](LICENSE)

A computer engineering lab built around one question: how fast do three object detectors process
the same frames? FocusGuard compares YOLOv8n, SSD300-VGG16, and Faster R-CNN in a live phone-alert
demo and a repeatable, headless benchmark. The demo detects visible phones, not whether someone
is paying attention.

## The three architectures

| | YOLOv8n | SSD300-VGG16 | Faster R-CNN R50-FPN v2 |
|---|---|---|---|
| Stages | One | One | Two |
| Box prediction | Anchor-free | Anchor-based (default boxes) | Anchor-based RPN, then per-region refinement |
| Backbone | CSP-style with C2f blocks | VGG16 | ResNet50 + Feature Pyramid Network |
| Input transform | Resize and letterbox | Fixed-size resize | Aspect-preserving resize and padding |
| Parameters | 3.2 M | 35.6 M | 43.7 M |

**YOLOv8n: one stage, anchor-free.** A single pass predicts, for each cell of three feature maps,
the distances from that cell to the four box edges plus class scores. There are no predefined box
shapes to match against, and the classification and box-regression heads are decoupled.

**SSD300: one stage, anchor-based.** Also a single pass, but each location on six feature maps of
decreasing resolution carries a fixed set of default boxes with different aspect ratios, 8,732 in
total. The network predicts class scores and offsets for every one.

**Faster R-CNN: two stages.** A Region Proposal Network first scans FPN feature maps with anchors
and proposes about a thousand regions likely to contain something. Each proposal is then cropped
from the feature map with RoIAlign and passed to a second head that classifies it and refines the
box.

## Architecture of this project

```mermaid
flowchart LR
    Cam[Webcam / video] --> Sel{Active model<br/>T to cycle}
    Sel --> Y[YOLOv8n]
    Sel --> S[SSD300-VGG16]
    Sel --> R[Faster R-CNN]
    Y & S & R --> Det["Common format<br/>(box, class name, score)"]
    Det --> Phone{cell phone?}
    Phone -->|yes| Alert[Alert window + red status]
    Phone -->|no| OK[FOCUSED]
```

All three models sit behind one `Detectors.detect()` method that returns
`(box, class name, score)` tuples, so the drawing and phone-check code does not know which model
ran. Classes are matched by name, which hides the fact that Ultralytics uses 80 COCO class indices
and torchvision uses 91. Models are loaded on first use, so startup only pays for YOLOv8n.

In live mode the two heavier models run on every 5th (SSD) or 10th (Faster R-CNN) frame and their
boxes are reused in between, which keeps the preview responsive. The on-screen number is the true
time per inference. Benchmark mode runs every model on every frame.

## Installation

```bash
git clone https://github.com/10yukine/focusguard-cv-benchmark.git
cd focusguard-cv-benchmark
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For GPU inference, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/>
before the last step. Model weights (about 310 MB in total) download automatically the first time
each model is used.

## Usage

### Live monitor

```bash
python focusguard.py
```

| Key | Action |
|---|---|
| `t` | Cycle YOLOv8n → SSD300 → Faster R-CNN |
| `q` | Quit |

| Option | Meaning |
|---|---|
| `--source 0` | Webcam index, or a path to a video file |
| `--video clip.mp4` | Clip to play in the alert window while a phone is visible. Not included; without it the alert is on-screen text only |

### Benchmark

```bash
python focusguard.py --benchmark 50
python focusguard.py --benchmark 50 --source recording.mp4
```

The benchmark captures up to N frames once. Each model gets 10 untimed warm-ups (more only if
needed to cover every source resolution), then three measured passes over the same frames in the
same order. The starting model rotates: YOLO → SSD → R-CNN, SSD → R-CNN → YOLO, R-CNN → YOLO → SSD.

Read the table as **end-to-end detector time per frame**: from a decoded BGR frame through
preprocessing, device transfers, inference and filtering to results ready on the CPU. Video
capture/decoding, model loading, drawing and report generation are excluded.

- **Model input** is the observed tensor width × height after resizing and padding. The three
  detectors get the same source frames, not necessarily the same tensor dimensions.
- **Median** is typical latency; **p95** shows the slower tail. Both use all measured frames
  across the three passes, with linear interpolation. **FPS** is frames divided by total measured
  seconds, not 1,000 divided by median latency.
- **Detections/frame** counts predictions that passed each model's threshold. This is a speed
  comparison, not an accuracy ranking. Measuring accuracy needs labelled frames and a score
  such as precision/recall against those labels.

### Recording a result

Use the same saved video, frame count, hardware and power settings. Run twice and inspect both
reports. If a model's medians differ by more than about 5%, investigate before publishing.
The output includes frame count and dimensions, device, package versions and a SHA-256 of each
checkpoint. If a hash or input size is unavailable, resolve it before publishing the comparison.
No results from this three-pass protocol are published here yet.

```bash
python focusguard.py --benchmark 50 --source recording.mp4 > run-1.txt
python focusguard.py --benchmark 50 --source recording.mp4 > run-2.txt
python -m pip freeze > requirements-run.lock
```

Keep the environment lock file beside any published report, not in place of the project's loose
`requirements.txt`. Record the clip identifier and command too; check that the files contain no
private paths or credentials before sharing.

Offline tests exercise the filter, drawing and benchmark bookkeeping with fake models. With the
requirements and pytest installed, run `python -m pytest -q`. No camera or checkpoints are needed.

**Related:** [Computer Vision Lab](https://github.com/10yukine/computer-vision-lab) covers image segmentation and hand landmark geometry. FocusGuard stays separate because its detector models and benchmarking setup are different.

## Acknowledgements

Built together with **Gwen Alyzza M. Peregrino**.

## License

MIT
