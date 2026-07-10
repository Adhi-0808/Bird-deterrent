import cv2
import argparse
import time
import os
import glob
from ultralytics import YOLO

def process_video(source, model, save_path=None):
    # Determine if source is an integer (webcam)
    is_webcam = str(source).isdigit()
    source_val = int(source) if is_webcam else source
    
    cap = cv2.VideoCapture(source_val)
    if not cap.isOpened():
        print(f"Error: Cannot open video source: {source}")
        return

    print(f"Starting video stream from {source}...")
    
    writer = None
    if save_path and not is_webcam:
        # Initialize VideoWriter
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps == 0 or fps != fps: # Handle nan or 0
            fps = 30.0
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
        print(f"Saving rendered video to {save_path}...")

    print("Press 'q' to skip to next video / quit, SPACE to pause/resume.")

    paused = False
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print(f"End of video stream {source}.")
                break

            # Run detection with strict threshold (0.75) to filter untrained species
            results = model(frame, conf=0.75, verbose=False)
            
            # Draw results on the frame
            annotated_frame = results[0].plot()
            
            if writer:
                writer.write(annotated_frame)
            
            # Display frame
            cv2.imshow("Unified Bird Detection", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Live Unified YOLO Bird Detection")
    parser.add_argument("--source", type=str, default="test_birds.f136.mp4", help="Path to video or 0 for webcam")
    parser.add_argument("--folder", type=str, help="Path to folder of videos to play sequentially")
    parser.add_argument("--model", type=str, default="runs/detect/bird_unified-2/weights/best.pt", help="Path to YOLO best.pt")
    parser.add_argument("--save", type=str, help="Path to save the output video (only works for single source)")
    parser.add_argument("--save-dir", type=str, help="Folder to save output videos when using --folder")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        return

    print(f"Loading unified YOLO model from: {args.model}")
    model = YOLO(args.model)

    if args.folder and os.path.isdir(args.folder):
        # Find all videos in folder
        extensions = ('*.mp4', '*.avi', '*.mov', '*.webm', '*.mkv')
        videos = []
        for ext in extensions:
            videos.extend(glob.glob(os.path.join(args.folder, ext)))
        
        if not videos:
            print(f"No videos found in {args.folder}")
            return
            
        print(f"Found {len(videos)} videos in {args.folder}. Playing sequentially...")
        for video in videos:
            save_path = None
            if args.save_dir:
                if not os.path.exists(args.save_dir):
                    os.makedirs(args.save_dir)
                filename = os.path.basename(video)
                save_path = os.path.join(args.save_dir, f"rendered_{filename}")
            process_video(video, model, save_path=save_path)
    else:
        # Process single source
        process_video(args.source, model, save_path=args.save)

if __name__ == '__main__':
    main()
