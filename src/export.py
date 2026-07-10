import argparse
from ultralytics import YOLO
import os

def main():
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX or TFLite for Edge Deployment")
    parser.add_argument("--model", type=str, default="runs/detect/bird_unified-2/weights/best.pt", help="Path to best.pt")
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "tflite"], help="Export format")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        return

    print(f"Loading model {args.model} for export...")
    model = YOLO(args.model)
    
    print(f"Exporting to {args.format}...")
    path = model.export(format=args.format, int8=False)
    print(f"Export successful! Saved to {path}")

if __name__ == '__main__':
    main()
