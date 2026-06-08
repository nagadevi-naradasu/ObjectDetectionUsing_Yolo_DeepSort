import os
import shutil
from ultralytics import YOLO

def main():
    weights_path = "weights/best.pt"
    if not os.path.exists(weights_path):
        print(f"Weights file not found at {weights_path}. Running with fallback...")
        if os.path.exists("yolov8n.pt"):
            weights_path = "yolov8n.pt"
        else:
            raise FileNotFoundError("No weights file found (neither weights/best.pt nor yolov8n.pt).")

    print(f"Loading weights from {weights_path}...")
    model = YOLO(weights_path)
    
    print("Exporting model to ONNX format (dynamic=True)...")
    # Exporting with dynamic=True gives us a dynamic batch size
    exported_file = model.export(format="onnx", dynamic=True, opset=12)
    
    # Target directory structure
    target_dir = "models/yolov8_onnx/1"
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, "model.onnx")
    
    # Locate the exported file and move to target_path
    if exported_file and os.path.exists(exported_file):
        shutil.move(exported_file, target_path)
        print(f"Model moved successfully to {target_path}")
    else:
        # Search in the same directory as the weights file
        dir_name = os.path.dirname(weights_path) or "."
        base_name = os.path.splitext(os.path.basename(weights_path))[0]
        possible_export = os.path.join(dir_name, f"{base_name}.onnx")
        if os.path.exists(possible_export):
            shutil.move(possible_export, target_path)
            print(f"Model moved successfully to {target_path}")
        else:
            # Check current working directory
            fallback_onnx = f"{base_name}.onnx"
            if os.path.exists(fallback_onnx):
                shutil.move(fallback_onnx, target_path)
                print(f"Model moved successfully to {target_path}")
            else:
                raise FileNotFoundError("Could not find the exported ONNX file.")

if __name__ == "__main__":
    main()
