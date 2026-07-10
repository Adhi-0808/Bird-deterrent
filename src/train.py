import os
from ultralytics import YOLO

def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    YAML_PATH = os.path.join(BASE_DIR, "config", "data.yaml")
    
    if not os.path.exists(YAML_PATH):
        print(f"Error: {YAML_PATH} not found. Did you run build_unified_dataset.py first?")
        return
        
    print(f"Training on dataset: {YAML_PATH}")
    
    # Load YOLOv8n base model
    model = YOLO("yolov8n.pt")
    
    # Train the model
    # We train for a few epochs for speed, you can increase this later
    results = model.train(
        data=YAML_PATH,
        epochs=15, 
        imgsz=640,
        batch=16,
        name="bird_unified",
        device=0 # Attempt to use GPU if available
    )
    
    print("\nTraining complete!")
    print(f"Best model saved to: {results.save_dir}/weights/best.pt")

if __name__ == '__main__':
    main()
