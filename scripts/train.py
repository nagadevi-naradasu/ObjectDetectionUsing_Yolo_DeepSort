import os
import shutil
import cv2
import numpy as np
from ultralytics import YOLO

def generate_synthetic_dataset():
    print("Generating synthetic dataset...")
    base_dir = "data"
    subdirs = [
        "train/images", "train/labels",
        "valid/images", "valid/labels"
    ]
    for subdir in subdirs:
        os.makedirs(os.path.join(base_dir, subdir), exist_ok=True)

    # Define simple synthetic objects to draw
    # 0: pedestrian (vertical rectangle), 1: vehicle (horizontal rectangle)
    def create_image_and_labels(img_path, label_path, objects):
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        # Background noise
        cv2.randn(img, (30, 30, 30), (10, 10, 10))
        
        labels_str = []
        for obj in objects:
            cls_id, x1, y1, x2, y2 = obj
            # Draw shapes
            color = (0, 0, 255) if cls_id == 0 else (255, 0, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            
            # Convert to YOLO format (class, x_center, y_center, width, height)
            w = (x2 - x1) / 640.0
            h = (y2 - y1) / 640.0
            x = (x1 + x2) / 2.0 / 640.0
            y = (y1 + y2) / 2.0 / 640.0
            labels_str.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            
        cv2.imwrite(img_path, img)
        with open(label_path, "w") as f:
            f.write("\n".join(labels_str))

    # Generate 4 train images
    create_image_and_labels(
        "data/train/images/img1.jpg", "data/train/labels/img1.txt",
        [[0, 100, 150, 150, 350], [1, 300, 300, 500, 420]]
    )
    create_image_and_labels(
        "data/train/images/img2.jpg", "data/train/labels/img2.txt",
        [[1, 50, 100, 250, 200], [0, 400, 200, 460, 400]]
    )
    create_image_and_labels(
        "data/train/images/img3.jpg", "data/train/labels/img3.txt",
        [[0, 200, 100, 250, 300]]
    )
    create_image_and_labels(
        "data/train/images/img4.jpg", "data/train/labels/img4.txt",
        [[1, 150, 250, 450, 450]]
    )

    # Generate 2 validation images
    create_image_and_labels(
        "data/valid/images/img_val1.jpg", "data/valid/labels/img_val1.txt",
        [[0, 120, 160, 170, 360], [1, 280, 290, 480, 410]]
    )
    create_image_and_labels(
        "data/valid/images/img_val2.jpg", "data/valid/labels/img_val2.txt",
        [[1, 60, 110, 260, 210]]
    )

    # Write data.yaml
    yaml_content = f"""path: ./data
train: train/images
val: valid/images

names:
  0: pedestrian
  1: vehicle
"""
    with open("data/data.yaml", "w") as f:
        f.write(yaml_content)
    print("Synthetic dataset created successfully.")

def main():
    # 1. Generate dataset
    generate_synthetic_dataset()

    # 2. Check for pre-cached weights
    weights_cache_path = "yolov8n.pt"
    if not os.path.exists(weights_cache_path):
        print("Pretrained weights 'yolov8n.pt' not found in root. Downloading...")
        
    # 3. Train
    print("Initializing YOLO model...")
    model = YOLO(weights_cache_path if os.path.exists(weights_cache_path) else "yolov8n.pt")
    
    print("Starting training...")
    model.train(
        data="data/data.yaml",
        epochs=300,
        imgsz=640,
        device="cpu",
        project="runs",
        name="train",
        verbose=True,
        workers=0,  # Prevents multiprocessing issues on Windows
        augment=False,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        fliplr=0.0,
        flipud=0.0
    )

    # 4. Save best.pt to weights/best.pt
    possible_paths = [
        "runs/detect/runs/train/weights/best.pt",
        "runs/detect/train/weights/best.pt",
        "runs/train/weights/best.pt"
    ]
    best_weights_path = None
    for path in possible_paths:
        if os.path.exists(path):
            best_weights_path = path
            break

    os.makedirs("weights", exist_ok=True)
    if best_weights_path:
        shutil.copy(best_weights_path, "weights/best.pt")
        print(f"Training completed. Saved best weights from {best_weights_path} to weights/best.pt")
    else:
        print("Warning: Trained weights not found. Using pretrained yolov8n.pt as fallback.")
        shutil.copy("yolov8n.pt", "weights/best.pt")
        print("Saved yolov8n.pt to weights/best.pt as fallback.")

if __name__ == "__main__":
    main()
