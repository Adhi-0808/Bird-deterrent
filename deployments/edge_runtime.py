import time
import cv2
import numpy as np
import RPi.GPIO as GPIO
from tensorflow.lite.python.interpreter import Interpreter

# --- HARDWARE CONFIGURATION ---
DETERRENT_PIN = 18  # GPIO pin controlling the physical deterrent relay/servo
GPIO.setmode(GPIO.BCM)
GPIO.setup(DETERRENT_PIN, GPIO.OUT)

# --- INFERENCE ENGINE INITIALIZATION ---
# Load the INT8 quantized brain optimized in Phase 4
interpreter = Interpreter(model_path="../runs/model_quantized.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def trigger_physical_deterrent():
    """Toggles the physical hardware to actuate the deterrent system safely."""
    GPIO.output(DETERRENT_PIN, GPIO.HIGH)
    time.sleep(1.5)  # Physical system timing limit
    GPIO.output(DETERRENT_PIN, GPIO.LOW)

# --- MAIN CYBER-PHYSICAL FEEDBACK LOOP ---
cap = cv2.VideoCapture(0)  # Open system hardware camera

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    # Image preprocessing to match model expectation (640x640 matrix)
    input_tensor = cv2.resize(frame, (640, 640))
    input_tensor = np.expand_dims(input_tensor, axis=0).astype(np.int8)
    
    # Set the input tensor value into the register
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    
    # Extract prediction outputs (Bounding boxes and confidence scores)
    predictions = interpreter.get_tensor(output_details[0]['index'])
    
    # Parse results for target threat classes (e.g., parakeets, class_id=0)
    # If confidence exceeds threshold, trigger hardware actuation
    if np.any(predictions[..., 4] > 0.75): 
        trigger_physical_deterrent()
        
cap.release()
GPIO.cleanup()
