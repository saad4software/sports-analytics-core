# Sports Analytics Core

A small Python toolkit for **football match video analysis**. It detects people in each frame with a YOLO model (COCO “person”), crops each detection, and uses **HSV color heuristics** to bucket players into coarse kit categories (for example white, red, yellow for officials, and background). Counts are drawn on the video and shown in an OpenCV window in real time.

This is a research or demo-style pipeline: color thresholds in `color_classifier.py` are simplified and may need tuning for your lighting, camera, and kit colors.

## Requirements

- **Python 3.12+**
- A **video file** (by default the app expects `sample.mp4` in the project root; see below)
- Optional: a **CUDA-capable GPU** for faster inference (PyTorch will use it when available)

## Setup

This repo is managed with [**uv**](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
```

That creates a virtual environment (for example `.venv`) and installs dependencies from `pyproject.toml` / `uv.lock`, including Ultralytics (YOLO), OpenCV, and NumPy.

If you do not use uv, create a virtual environment and install the same dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install "numpy>=2.4.4" "opencv-python>=4.13.0.92" "ultralytics>=8.4.48"
```

## Run

1. Place an input video named **`sample.mp4`** next to `main.py`, **or** edit `video_path` in `main.py` to point at your file.

2. Start the pipeline:

```bash
uv run python main.py
```

If you installed with pip into an activated virtual environment, use `python main.py` instead.

On first run, Ultralytics will **download** the default weights (`yolo26x.pt` as configured in `detector.py`). That can take a while and needs disk space.

3. An OpenCV window titled **Football Analysis** shows the annotated video. Press **`q`** while that window is focused to quit.

## Project layout

| File | Role |
|------|------|
| `main.py` | Entry point: builds `FootballCounter` and processes the configured video path. |
| `detector.py` | YOLO inference on frames, per-person crops, team label via `identify_team`, drawing and display loop. |
| `color_classifier.py` | HSV masks and scoring to assign a coarse team/ref/background label to a player crop. |

## Customization

- **Different video:** change `video_path` in `main.py`.
- **Model size or weights:** pass another checkpoint to `FootballCounter(...)` in `detector.py` or change `DEFAULT_MODEL` (smaller models are faster but less accurate on small or crowded players).
- **Kit colors / lighting:** adjust the HSV ranges and the minimum pixel threshold in `color_classifier.py`.
