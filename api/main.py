import os
import uuid
import time
import shutil
import asyncio
import logging
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import tritonclient.http as httpclient
from deep_sort_realtime.deepsort_tracker import DeepSort

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api_server")

app = FastAPI(title="Real-Time Object Detection and Tracking API")

# Configuration from environment variables
TRITON_URL = os.getenv("TRITON_URL", "triton:8001")
MODEL_NAME = os.getenv("MODEL_NAME", "yolov8_onnx")
OUTPUT_DIR = "/app/output"

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Helper lists for classes
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]

CUSTOM_CLASSES = ["pedestrian", "vehicle"]

def get_class_label(class_id: int, num_classes: int) -> str:
    if num_classes == 2:
        if 0 <= class_id < len(CUSTOM_CLASSES):
            return CUSTOM_CLASSES[class_id]
    elif num_classes == 80:
        if 0 <= class_id < len(COCO_CLASSES):
            return COCO_CLASSES[class_id]
    return f"class_{class_id}"

# Triton client initialization
def get_triton_client():
    try:
        # Create a client with 10s connection timeout and 30s request timeout
        client = httpclient.InferenceServerClient(url=TRITON_URL, connection_timeout=10.0, network_timeout=30.0)
        return client
    except Exception as e:
        logger.error(f"Failed to create Triton client: {e}")
        raise HTTPException(status_code=503, detail="Triton server not reachable")

# Inference helper
def run_triton_inference(client, img_bgr):
    orig_h, orig_w = img_bgr.shape[:2]
    
    # Preprocessing
    img_resized = cv2.resize(img_bgr, (640, 640))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb.astype(np.float32) / 255.0
    img_chw = np.transpose(img_normalized, (2, 0, 1))
    input_data = np.expand_dims(img_chw, axis=0) # Shape: (1, 3, 640, 640)

    # Set up input and output metadata
    inputs = [httpclient.InferInput("images", input_data.shape, "FP32")]
    inputs[0].set_data_from_numpy(input_data)
    
    outputs = [httpclient.InferRequestedOutput("output0")]

    # Perform inference
    try:
        start_time = time.time()
        response = client.infer(MODEL_NAME, inputs, outputs=outputs)
        latency_ms = (time.time() - start_time) * 1000
        output_data = response.as_numpy("output0") # Shape: (1, C, 8400)
    except Exception as e:
        logger.error(f"Triton inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    predictions = output_data[0] # Shape: (C, 8400)
    num_classes = predictions.shape[0] - 4

    boxes = []
    confidences = []
    class_ids = []

    # Parse boxes
    for i in range(predictions.shape[1]):
        box_scores = predictions[4:, i]
        class_id = np.argmax(box_scores)
        confidence = box_scores[class_id]
        if confidence > 0.25:
            x_center, y_center, w, h = predictions[:4, i]
            # Convert center x,y,w,h to top-left corner x,y,w,h
            x1 = x_center - w / 2.0
            y1 = y_center - h / 2.0
            boxes.append([x1, y1, w, h])
            confidences.append(float(confidence))
            class_ids.append(int(class_id))

    # Apply NMS
    indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.25, nms_threshold=0.45)
    
    detections = []
    x_scale = orig_w / 640.0
    y_scale = orig_h / 640.0

    if len(indices) > 0:
        for idx in indices.flatten():
            w_box, h_box = boxes[idx][2], boxes[idx][3]
            x_box, y_box = boxes[idx][0], boxes[idx][1]
            
            # Scale coordinates back to original image resolution
            x1 = max(0.0, float(x_box * x_scale))
            y1 = max(0.0, float(y_box * y_scale))
            x2 = min(float(orig_w), float((x_box + w_box) * x_scale))
            y2 = min(float(orig_h), float((y_box + h_box) * y_scale))
            
            class_id = class_ids[idx]
            label = get_class_label(class_id, num_classes)
            
            detections.append({
                "box": [x1, y1, x2, y2],
                "label": label,
                "confidence": confidences[idx],
                "class_id": class_id
            })

    return detections, latency_ms

# Video processing background task
def process_video_task(input_path: str, output_filename: str):
    logger.info(f"Background video processing started for {input_path}")
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        logger.error(f"Failed to open video file {input_path}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize Triton client and DeepSORT
    client = get_triton_client()
    tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0, max_cosine_distance=0.2)
    
    frame_idx = 0
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            # 1. Run detection
            try:
                detections, _ = run_triton_inference(client, frame)
            except Exception as e:
                logger.error(f"Inference error at frame {frame_idx}: {e}")
                continue
                
            # 2. Convert to tracker format: [ [left, top, w, h], confidence, class_id ]
            bbs = []
            for det in detections:
                x1, y1, x2, y2 = det["box"]
                w_box = x2 - x1
                h_box = y2 - y1
                bbs.append([[x1, y1, w_box, h_box], det["confidence"], det["class_id"]])
                
            # 3. Update tracks
            tracks = tracker.update_tracks(bbs, frame=frame)
            
            # 4. Annotate frame
            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = track.track_id
                # Get bounding box coordinates
                l, t, r, b = track.to_ltrb()
                # Clip coords
                l, t, r, b = max(0, int(l)), max(0, int(t)), min(width, int(r)), min(height, int(b))
                
                # Fetch class and label
                class_id = track.get_class()
                # Use standard fallback class size (2 or 80)
                label = get_class_label(class_id if class_id is not None else 0, 2 if len(CUSTOM_CLASSES) > 0 else 80)
                
                # Draw box
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                # Draw ID and label
                text = f"{label} ID:{track_id}"
                cv2.putText(frame, text, (l, max(15, t - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
            # Write annotated frame
            out.write(frame)
            
        logger.info(f"Background video processing completed. Saved to {output_path}")
    except Exception as e:
        logger.error(f"Error processing video frames: {e}")
    finally:
        cap.release()
        out.release()
        # Clean up temporary upload file
        if os.path.exists(input_path):
            os.remove(input_path)

# ----------------- FastAPI Endpoints -----------------

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image")
        
    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image encoding")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {str(e)}")
        
    client = get_triton_client()
    detections, _ = run_triton_inference(client, img)
    
    # Format according to schema: box [x1, y1, x2, y2], label, confidence
    formatted_detections = []
    for det in detections:
        formatted_detections.append({
            "box": det["box"],
            "label": det["label"],
            "confidence": det["confidence"]
        })
        
    return {"detections": formatted_detections}

@app.post("/track/video")
async def track_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if file.content_type and not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not a video")
        
    # Save upload file to a temporary location
    temp_dir = "/tmp/uploads"
    os.makedirs(temp_dir, exist_ok=True)
    file_id = str(uuid.uuid4())
    temp_filename = f"{file_id}_{file.filename}"
    temp_path = os.path.join(temp_dir, temp_filename)
    
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to write temporary file: {str(e)}")
        
    # Schedule background processing
    output_filename = f"tracked_video_{file_id}.mp4"
    background_tasks.add_task(process_video_task, temp_path, output_filename)
    
    return {
        "message": "Video processing started.",
        "output_filename": output_filename
    }

@app.websocket("/track/ws")
async def track_ws(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection established")
    
    # Initialize tracker & client for this connection
    tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0, max_cosine_distance=0.2)
    client = get_triton_client()
    
    frame_index = 0
    try:
        while True:
            # Receive binary frame
            data = await websocket.receive_bytes()
            frame_index += 1
            
            # Decode frame
            np_arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "Invalid frame data"})
                continue
                
            orig_h, orig_w = frame.shape[:2]
            
            # Run detection
            detections, _ = run_triton_inference(client, frame)
            
            # Format detections for DeepSORT: [ [left, top, w, h], confidence, class_id ]
            bbs = []
            for det in detections:
                x1, y1, x2, y2 = det["box"]
                w_box = x2 - x1
                h_box = y2 - y1
                bbs.append([[x1, y1, w_box, h_box], det["confidence"], det["class_id"]])
                
            # Update tracks
            tracks = tracker.update_tracks(bbs, frame=frame)
            
            # Format tracks for response
            response_tracks = []
            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = int(track.track_id)
                l, t, r, b = track.to_ltrb()
                # Clip box coordinates
                l, t, r, b = max(0.0, float(l)), max(0.0, float(t)), min(float(orig_w), float(r)), min(float(orig_h), float(b))
                
                class_id = track.get_class()
                label = get_class_label(class_id if class_id is not None else 0, 2 if len(CUSTOM_CLASSES) > 0 else 80)
                
                response_tracks.append({
                    "track_id": track_id,
                    "box": [l, t, r, b],
                    "label": label
                })
                
            # Send results back to client
            await websocket.send_json({
                "frame_index": frame_index,
                "tracks": response_tracks
            })
            
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass
