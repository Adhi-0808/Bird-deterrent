# Vision-Based Bird Deterrence System

## Abstract/Overview
A real-time, highly efficient computer vision system designed to identify specific avian species that threaten agricultural yields or property. The system utilizes a unified, single-stage YOLOv8 Nano (`yolov8n`) architecture to detect and classify birds simultaneously with high precision, eliminating the overhead of secondary classification models.

> **Hardware Note:** While we trained a robust neural network on thousands of images, the underlying architecture (`yolov8n.pt`) is extremely lightweight. This "Nano" model is specifically designed for high-speed inference. When optimized using frameworks like ONNX or TensorRT, this system can successfully run in real-time on resource-constrained hardware such as a Raspberry Pi 4/5 or Jetson Nano, making it viable for field deployments.

## System Architecture Diagram
```mermaid
graph TD
    A[Camera Feed / Video Source] --> B[YOLOv8n Neural Network]
    B --> C{Bird Detected?}
    C -- Yes --> D[Bounding Box & Classification]
    D --> E[Trigger Deterrence Mechanism]
    C -- No --> A
```

## Optimization Matrix
| Model Architecture | Parameters | Input Size | Speed (Inference/img) | Accuracy (mAP50-95) |
|--------------------|------------|------------|-----------------------|---------------------|
| Two-Stage (YOLO + MobileNetV2) | >5.5M      | 224x224 (Cropped) | ~15ms | Unstable |
| **Unified YOLOv8n (Current)** | **3.0M** | **640x640 (Full)** | **~3.2ms** | **0.653** |

## Species Limitation Notice
> **IMPORTANT**: This neural network has been explicitly trained and calibrated *only* for the following specific species:
> - Crows
> - Mynahs
> - Parakeets
> - Peacocks
> - Pigeons
> - Sparrows
>
> Any other bird species outside of this training distribution will not be identified correctly. Expanding the model's knowledge requires sourcing new datasets and retraining the system on those specific targets. 

## Hardware Deployment & Geometric Constraints

### Physical Actuation (The Deterrent)
- **Mechanism:** The system bridges the digital detection state to physical space using a low-latency GPIO trigger linked to a high-decibel acoustic transducer or a mechanical servo arm.
- **Fail-Safe Control Loop:** To avoid constant mechanical wear or over-actuation, the code implements a hard temporal cool-down period (e.g., 5 seconds) post-actuation.

### Optical Geometry & Sensor Field of View (FOV)
The effective area covered by your system is bounded strictly by the camera's optics.
- **Horizontal Field of View (HFOV):** If using a standard Raspberry Pi Camera Module V2, the lens provides an HFOV of 62.2°.
- **Coverage Calculation:** The physical width ($W$) of the field monitored at a target range distance ($d$) is determined by the geometric formula:
  $$W = 2 \cdot d \cdot \tan\left(\frac{\text{HFOV}}{2}\right)$$

### The Latency Boundary Condition
At a target distance of 10 meters, the camera sweeps a linear width of approximately 12 meters. If a parakeet flies across this field at 8 meters per second ($8\text{ m/s}$), it stays inside the frame for exactly 1.5 seconds. Therefore, your total loop latency (image capture + inference run + hardware switch time) must sit well below 1.5 seconds to actuate before the target exits the space.

This mathematical limitation dictates our choice to use the aggressively quantized YOLOv8n model, ensuring our hardware works within the strict boundaries of space and time.

## Running the Pipeline

### Inference
To run real-time inference on a video source or webcam:
```bash
# Webcam inference
python src/inference.py --source 0

# Video inference
python src/inference.py --source /path/to/video.mp4

# Batch processing a folder of videos
python src/inference.py --folder /path/to/folder --save-dir results/
```

### Training
To retrain the model on new data:
```bash
python src/train.py
```

### Datasets & Weights
Raw image datasets and massive binary weight files (`.pt`, `.onnx`) are deliberately excluded from this repository via `.gitignore` to maintain version control integrity and prevent bloat. If you need the raw dataset, please reach out to the repository maintainer for the hosted dataset link (e.g., Roboflow or Kaggle).
