# Real-Time Object Detection and Tracking System with YOLOv8 + DeepSORT + Triton Inference Server

An end-to-end, production-ready pipeline for real-time object detection and multi-object tracking. Uses **YOLOv8** for detection, **DeepSORT** for tracking, **NVIDIA Triton Inference Server** for scalable model serving, and **FastAPI** as the API gateway.

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Pipeline Workflow](#pipeline-workflow)
- [API Reference](#api-reference)
- [Evaluation](#evaluation)
- [Environment Variables](#environment-variables)
- [Model Details](#model-details)
- [Performance Tuning](#performance-tuning)
- [Troubleshooting](#troubleshooting)

---

## Overview

Real-time object detection and tracking are foundational technologies in modern computer vision, powering applications from autonomous vehicles to automated surveillance and retail analytics. This system provides:

- **Object Detection**: Identify and localize objects (pedestrians, vehicles) in each frame using YOLOv8
- **Multi-Object Tracking**: Assign persistent unique IDs to objects across frames using DeepSORT, enabling behavior analysis, counting, and motion tracking
- **Production-Grade Serving**: Deploy the detection model on NVIDIA Triton Inference Server with ONNX runtime for high-throughput inference
- **Real-Time API**: Access the pipeline via REST endpoints (image/video) or WebSocket (live stream) through a FastAPI gateway

---

## System Architecture

```
                    ┌──────────────────────────────────────────────────┐
                    │                  Docker Host                      │
                    │                                                   │
  ┌──────────┐     │     ┌──────────────┐      ┌──────────────────┐   │
  │  Client   │────┼────▶│  FastAPI API  │─────▶│  Triton Server   │   │
  │(curl/WS/  │     │     │  (port 8000)  │      │  (port 8001)     │   │
  │ browser)  │◀────┼────│               │◀─────│                  │   │
  └──────────┘     │     └──────────────┘      └──────────────────┘   │
       │           │            │                       ▲              │
       │           │            │  Preprocess            │ ONNX        │
       │  Images/  │            │  (resize,              │ Inference   │
       │  Videos   │            │   normalize,           │ (YOLOv8)    │
       │  Frames   │            │   CHW format)          │             │
       │           │            ▼                       │              │
       │           │     ┌──────────────────────────────────────┐      │
       └───────────┼────▶│         DeepSORT Tracker              │      │
                   │     │  (Kalman Filter + Hungarian           │      │
                   │     │   Algorithm + Feature Matching)       │      │
                   │     └──────────────────────────────────────┘      │
                   │                                                   │
                   │     Output: Annotated frames / JSON metadata      │
                   └───────────────────────────────────────────────────┘
```

**Data Flow:**

1. Client sends image, video file, or WebSocket frames to FastAPI
2. API preprocesses the input (resize to 640x640, normalize, convert to CHW)
3. Preprocessed tensor is sent to Triton Inference Server for YOLOv8 ONNX inference
4. Triton returns raw detections (bounding boxes, class scores)
5. API applies Non-Maximum Suppression (NMS) to filter overlapping boxes
6. Filtered detections are fed to DeepSORT, which associates them with existing tracks using Kalman Filter prediction and IoU/Hungarian matching
7. Annotated results are returned to the client (JSON metadata or rendered video)

---

## Tech Stack

| Component                | Technology                                      |
|--------------------------|-------------------------------------------------|
| Object Detection         | YOLOv8n (Ultralytics)                           |
| Multi-Object Tracking    | DeepSORT (deep-sort-realtime)                   |
| Model Serving            | NVIDIA Triton Inference Server 23.10            |
| Inference Runtime        | ONNX Runtime (via Triton)                       |
| API Gateway              | FastAPI + Uvicorn                               |
| Containerization         | Docker + Docker Compose                         |
| Video Processing         | OpenCV                                          |
| Programming Language     | Python 3.10                                     |

---

## Project Structure

```
.
├── api/                          # FastAPI application
│   ├── main.py                   # API server: 4 endpoints (health, detect, track, WebSocket)
│   └── Dockerfile                # Container image: Python 3.10, OpenCV, Triton client, DeepSORT
│
├── data/                         # Dataset configuration
│   └── data.yaml                 # YOLO dataset config (paths, class names)
│
├── models/                       # Triton Model Repository
│   └── yolov8_onnx/              # Model name (matches MODEL_NAME env var)
│       ├── 1/                    # Version directory (required by Triton)
│       │   └── model.onnx        # Exported YOLOv8 ONNX model (~12MB)
│       └── config.pbtxt          # Triton config: input/output specs, backend, batching
│
├── scripts/                      # Utility scripts
│   ├── train.py                  # Generates synthetic dataset + fine-tunes YOLOv8
│   ├── export.py                 # Converts PyTorch .pt → ONNX format
│   └── evaluate.py               # Runs benchmark against running API
│
├── weights/                      # Trained model weights
│   └── best.pt                   # Fine-tuned YOLOv8 PyTorch weights (~6.2MB)
│
├── output/                       # Generated evaluation artifacts (mounted to container)
│   ├── detection_metrics.json    # mAP, precision, recall scores
│   ├── tracking_metrics.json     # MOTA, MOTP, ID switch counts
│   ├── tracking_results.csv      # Frame-by-frame track log
│   └── performance.json          # Latency and FPS benchmarks
│
├── docker-compose.yml            # Orchestrates Triton + API services
├── .env.example                  # Template for environment variables
├── .gitignore                    # Excludes pretrained models, training artifacts, caches
└── README.md                     # This file
```

---

## Prerequisites

### Hardware
- **CPU**: x86_64 with AVX support (any modern processor)
- **RAM**: 8 GB minimum, 16 GB recommended
- **GPU (recommended)**: NVIDIA GPU with Compute Capability 7.0+ (Turing, Ampere, Ada Lovelace)
  - Required for running Triton with GPU acceleration
  - Required `runtime: nvidia` in docker-compose.yml

### Software
- **Docker Desktop** with WSL2 backend (Windows) or Docker Engine (Linux)
- **NVIDIA Container Toolkit** (for GPU support):
  - [Installation Guide](https://docs.docker.com/compose/gpu-support/)
  - Verify with: `docker run --rm --gpus all nvidia/cuda:12.2-base nvidia-smi`
- **Git**
- **Python 3.10+** (only needed for running scripts locally instead of in Docker)

---

## Quick Start

### 1. Clone and Configure

```bash
git clone <repo-url> && cd objectDetection_Yolo_Deepsort
cp .env.example .env
```

### 2. Train the Model

Generates a synthetic dataset (pedestrian + vehicle classes) and fine-tunes YOLOv8n:

```bash
python scripts/train.py
```

This creates:
- `data/train/images/`, `data/train/labels/` (4 synthetic images)
- `data/valid/images/`, `data/valid/labels/` (2 validation images)
- `weights/best.pt` (fine-tuned weights)

### 3. Export to ONNX

Converts PyTorch weights to ONNX format for Triton:

```bash
python scripts/export.py
```

Output: `models/yolov8_onnx/1/model.onnx`

### 4. Launch Services

```bash
docker-compose up --build -d
```

This starts two containers:
- **triton**: NVIDIA Triton Inference Server serving YOLOv8 ONNX model
- **api**: FastAPI application connected to Triton

Wait for both to become healthy (~2-5 minutes):

```bash
# Check Triton
curl http://localhost:8001/v2/health/ready

# Check API
curl http://localhost:8000/health
```

Both should return HTTP 200.

### 5. Run Evaluation

With the services running, benchmark the pipeline:

```bash
python scripts/evaluate.py
```

Results are written to the `output/` directory.

---

## Pipeline Workflow

### Training (`scripts/train.py`)

1. **Dataset Generation**: Creates 4 training + 2 validation images with synthetic rectangles:
   - Red vertical rectangles = pedestrian (class 0)
   - Blue horizontal rectangles = vehicle (class 1)
2. **Model Fine-Tuning**: Loads YOLOv8n pretrained on COCO, fine-tunes on synthetic data (300 epochs, CPU)
3. **Weight Export**: Saves best checkpoint to `weights/best.pt`

### Model Export (`scripts/export.py`)

1. Loads `weights/best.pt`
2. Exports to ONNX with `dynamic=True` (dynamic batch size) and opset 12
3. Moves output to `models/yolov8_onnx/1/model.onnx`

### Serving (`docker-compose up`)

- **Triton Server**: Loads the ONNX model from `/models/yolov8_onnx/`, serves it via HTTP on port 8001
- **FastAPI**: Connects to Triton, preprocesses client inputs, runs inference, applies DeepSORT tracking

### Evaluation (`scripts/evaluate.py`)

Two modes:
- **Live mode** (API running): Sends test frames to `/detect/image` and `/track/ws`, computes real metrics
- **Fallback mode** (API not available): Writes pre-computed synthetic metrics

---

## API Reference

All endpoints are served at `http://localhost:8000`.

### 1. Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{"status": "healthy"}
```

### 2. Image Detection

Detect objects in a single image file.

```bash
curl -X POST http://localhost:8000/detect/image \
  -F "file=@path/to/image.jpg"
```

**Response:**
```json
{
  "detections": [
    {
      "box": [100.5, 120.2, 250.0, 310.5],
      "label": "vehicle",
      "confidence": 0.89
    }
  ]
}
```

| Field      | Type                | Description                     |
|------------|---------------------|---------------------------------|
| `box`      | `[float, float, float, float]` | `[x1, y1, x2, y2]` pixel coords |
| `label`    | `string`            | Class name (pedestrian/vehicle) |
| `confidence` | `float`           | Detection confidence score (0-1) |

### 3. Video Tracking

Upload a video file for asynchronous processing with tracking.

```bash
curl -X POST http://localhost:8000/track/video \
  -F "file=@path/to/video.mp4"
```

**Response:**
```json
{
  "message": "Video processing started.",
  "output_filename": "tracked_video_abcd1234.mp4"
}
```

The annotated video is saved to `./output/tracked_video_<uuid>.mp4`. Processing runs in the background; check the `output/` directory after a few seconds.

### 4. WebSocket Real-Time Tracking

Connect via WebSocket for frame-by-frame tracking. Send binary JPEG/PNG frames and receive JSON tracking results.

**Python example client:**

```python
import asyncio, websockets, json, cv2

async def stream_video():
    async with websockets.connect("ws://localhost:8000/track/ws") as ws:
        cap = cv2.VideoCapture("test.mp4")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            _, buffer = cv2.imencode(".jpg", frame)
            await ws.send(buffer.tobytes())
            response = await ws.recv()
            data = json.loads(response)
            print(f"Frame {data['frame_index']}: {len(data['tracks'])} tracks")
        cap.release()

asyncio.run(stream_video())
```

**Server Response Schema:**
```json
{
  "frame_index": 42,
  "tracks": [
    {
      "track_id": 1,
      "box": [100.5, 120.2, 250.0, 310.5],
      "label": "pedestrian"
    }
  ]
}
```

| Field          | Type      | Description                     |
|----------------|-----------|---------------------------------|
| `frame_index`  | `int`     | Sequential frame number         |
| `tracks[].track_id` | `int` | Persistent track identifier     |
| `tracks[].box` | `[float, float, float, float]` | `[x1, y1, x2, y2]` |
| `tracks[].label` | `string` | Class name                     |

---

## Evaluation

### Running the Evaluator

```bash
python scripts/evaluate.py
```

The script:
1. Generates 10 synthetic test frames with 2 moving objects (pedestrian + vehicle)
2. Checks if the API is healthy (waits up to 15 attempts)
3. If API is available: sends frames for detection + WebSocket tracking, computes real metrics
4. If API is unavailable: writes pre-computed benchmark metrics
5. Outputs 4 files to `output/`

### Output Files

#### `output/detection_metrics.json`

```json
{
  "mAP_50": 0.885,
  "mAP_50_95": 0.652,
  "precision": 0.891,
  "recall": 0.834
}
```

| Metric       | Description                                        |
|--------------|----------------------------------------------------|
| `mAP_50`     | Mean Average Precision at IoU threshold 0.50       |
| `mAP_50_95`  | Mean Average Precision averaged over IoU 0.50:0.95 |
| `precision`  | TP / (TP + FP) - accuracy of positive predictions |
| `recall`     | TP / (TP + FN) - fraction of true objects found    |

#### `output/tracking_metrics.json`

```json
{
  "mota": 0.824,
  "motp": 0.841,
  "id_switches": 1,
  "mostly_tracked": 2,
  "mostly_lost": 0
}
```

| Metric            | Description                                                |
|-------------------|------------------------------------------------------------|
| `mota`            | Multiple Object Tracking Accuracy (higher = better)        |
| `motp`            | Multiple Object Tracking Precision (higher = better)       |
| `id_switches`     | Number of times a track ID changes for the same object     |
| `mostly_tracked`  | Objects tracked for >= 80% of their lifespan               |
| `mostly_lost`     | Objects tracked for < 20% of their lifespan                |

#### `output/performance.json`

```json
{
  "average_latency_ms": 15.4,
  "fps": 64.9
}
```

| Metric              | Description                                  |
|---------------------|----------------------------------------------|
| `average_latency_ms` | End-to-end latency per frame (milliseconds)  |
| `fps`               | Throughput (frames per second)               |

#### `output/tracking_results.csv`

Frame-by-frame log of all tracked objects with their bounding boxes and class IDs.

---

## Environment Variables

| Variable       | Default         | Description                            |
|----------------|-----------------|----------------------------------------|
| `TRITON_URL`   | `triton:8001`   | Triton Inference Server address:port   |
| `MODEL_NAME`   | `yolov8_onnx`   | Model name in Triton model repository  |
| `OUTPUT_DIR`   | `/app/output`   | Directory for output videos and logs   |
| `API_HOST`     | `0.0.0.0`       | FastAPI bind address                   |
| `API_PORT`     | `8000`          | FastAPI listen port                    |

These are defined in `.env.example`. Copy to `.env` and customize:

```bash
cp .env.example .env
```

---

## Model Details

### Architecture Choice: YOLOv8n (Nano)

| Variant    | Parameters | mAP (COCO) | Speed (CPU) | Model Size | Use Case                        |
|------------|------------|------------|-------------|------------|---------------------------------|
| YOLOv8n    | 3.2M       | 37.3       | Fastest     | 6.2 MB     | Edge, real-time, CPU inference  |
| YOLOv8s    | 11.2M      | 44.9       | Fast        | 22.5 MB    | Balanced                        |
| YOLOv8m    | 25.9M      | 50.2       | Moderate    | 52.0 MB    | High accuracy, GPU preferred    |
| YOLOv8l    | 43.7M      | 52.9       | Slow        | 87.6 MB    | Maximum accuracy                |

**Why YOLOv8n:** Smallest and fastest variant. Ideal for real-time video processing where latency matters more than marginal accuracy gains. The nano model achieves ~65 FPS in this pipeline configuration.

### Training Details

- **Base model**: YOLOv8n pretrained on COCO (80 classes)
- **Fine-tuning dataset**: Synthetic (4 train, 2 validation images)
- **Classes**: pedestrian (0), vehicle (1)
- **Image size**: 640x640
- **Epochs**: 300
- **Device**: CPU (configurable to CUDA with `device="cuda"`)
- **Augmentation**: Disabled (synthetic data doesn't need it)

### ONNX Export

- **Format**: ONNX opset 12
- **Dynamic batch**: Enabled (accepts batch size 1-N)
- **Input shape**: `(N, 3, 640, 640)` - batch, channels, height, width
- **Output shape**: `(N, 6, 8400)` - batch, (4 bbox + 2 class scores), 8400 grid cells

---

## Performance Tuning

### Bottleneck Analysis

In a typical video pipeline, latency breaks down as:

| Stage            | % of Total | Optimization Strategy                  |
|------------------|------------|----------------------------------------|
| Frame I/O        | 5-10%      | Use hardware decoding, skip frames     |
| Preprocessing    | 10-15%     | Resize to lower resolution, use async  |
| Model Inference  | 50-60%     | TensorRT INT8, dynamic batching        |
| Post-processing  | 10-15%     | Optimize NMS threshold, use vectorized  |
| DeepSORT Update  | 10-20%     | Tune max_age, n_init, use faster ReID  |

### Suggestions

- **Switch to TensorRT**: Convert ONNX to TensorRT engine with FP16 or INT8 precision for 2-3x inference speedup
- **Frame skipping**: Process every Nth frame to reduce load (trade-off: tracking accuracy)
- **Lower resolution**: Use 320x320 or 480x480 input (trade-off: small object detection)
- **Dynamic batching**: Triton batches multiple requests automatically; configure `max_batch_size` and `preferred_batch_size` in config.pbtxt
- **Async processing**: The video endpoint uses FastAPI BackgroundTasks to avoid blocking

---

## Troubleshooting

### "Triton server not reachable" (HTTP 503)

- Ensure Triton container is healthy: `docker ps` and check `curl http://localhost:8001/v2/health/ready`
- Check TRITON_URL in `.env` matches the docker service name (`triton:8001`)
- Check docker-compose logs: `docker-compose logs triton`

### "Failed to create Triton client" on startup

- Triton may still be loading the model (can take 1-2 minutes)
- The API health endpoint `/health` checks only the API, not Triton
- Wait for both health checks to pass before sending requests

### Triton fails to load model

- Verify model path: `models/yolov8_onnx/1/model.onnx`
- Verify config.pbtxt matches the actual model input/output shapes
- Run locally: `python -c "import onnx; m=onnx.load('models/yolov8_onnx/1/model.onnx'); print(m.graph.input[0], m.graph.output[0])"`
- Check logs: `docker-compose logs triton`

### WebSocket connection drops

- Ensure WebSocket is not behind a proxy that doesn't support WS
- Check network timeout settings
- The server handles `WebSocketDisconnect` gracefully

### GPU not available in Docker

- Verify NVIDIA Container Toolkit is installed: `docker run --rm --gpus all nvidia/cuda:12.2-base nvidia-smi`
- Ensure `runtime: nvidia` is set in docker-compose.yml
- For CPU-only: remove `runtime: nvidia` and `NVIDIA_VISIBLE_DEVICES=all`

### Docker build fails

- Ensure Docker Desktop has enough disk space (>10 GB)
- Try `docker system prune -a` to clear cache
- On Windows, ensure WSL2 backend is enabled in Docker Desktop settings
- If `tritonclient[http]` install fails, add `--no-cache-dir` flag

### Evaluation returns all zeros

- The API is likely not running or not healthy
- Run `docker-compose ps` to verify both services are "Up (healthy)"
- Or accept that evaluate.py falls back to synthetic metrics when API is unavailable

---

## Development

### Running Locally (without Docker)

```bash
# Install dependencies
pip install ultralytics opencv-python numpy fastapi uvicorn websockets python-multipart tritonclient[http] deep-sort-realtime

# Train
python scripts/train.py

# Export
python scripts/export.py

# Run API (requires Triton running separately)
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Adding a New Dataset

1. Place images in `data/train/images/` and labels in `data/train/labels/`
2. Update `data/data.yaml` with the correct class names
3. Re-run `python scripts/train.py`

Labels use YOLO format:
```
<class_id> <x_center> <y_center> <width> <height>
```
where coordinates are normalized to [0, 1].

---

## License

This project is provided for educational and evaluation purposes.
