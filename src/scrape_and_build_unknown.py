import os
import shutil
import random
from bing_image_downloader import downloader
from ultralytics import YOLO

def main():
    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # bird_det
    UNIFIED_DATASET_DIR = os.path.join(BASE_DIR, "unified_dataset")
    DOWNLOAD_DIR = os.path.join(BASE_DIR, "downloads_unknown")
    
    TRAIN_IMG_DIR = os.path.join(UNIFIED_DATASET_DIR, "train", "images")
    TRAIN_LBL_DIR = os.path.join(UNIFIED_DATASET_DIR, "train", "labels")
    VAL_IMG_DIR = os.path.join(UNIFIED_DATASET_DIR, "val", "images")
    VAL_LBL_DIR = os.path.join(UNIFIED_DATASET_DIR, "val", "labels")

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    os.makedirs(TRAIN_IMG_DIR, exist_ok=True)
    os.makedirs(TRAIN_LBL_DIR, exist_ok=True)
    os.makedirs(VAL_IMG_DIR, exist_ok=True)
    os.makedirs(VAL_LBL_DIR, exist_ok=True)

    queries = ["eagle flying", "hawk perching", "duck pond", "owl tree"]
    for q in queries:
        try:
            downloader.download(q, limit=40, output_dir=DOWNLOAD_DIR, adult_filter_off=True, force_replace=False, timeout=60, verbose=False)
        except Exception as e:
            print(f"Error downloading {q}: {e}")

    # Load generic YOLO to detect birds (class 14 or 16 depending on coco. 
    # In yolov8n COCO, bird is 14 (0-indexed: 0=person, 1=bicycle... 14=bird, wait let's check. 
    # Actually, we can just use class names in ultralytics)
    model = YOLO("yolov8n.pt")
    
    print("Auto-annotating downloaded unknown birds...")
    
    img_idx = 0
    for root, _, files in os.walk(DOWNLOAD_DIR):
        for file in files:
            if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            img_path = os.path.join(root, file)
            results = model(img_path, verbose=False)
            
            # Find boxes that are "bird" (COCO class id 14 or 16 usually, but let's check names)
            bird_boxes = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    class_name = r.names[cls_id]
                    if class_name == 'bird':
                        x_center, y_center, width, height = box.xywhn[0]
                        bird_boxes.append(f"6 {x_center} {y_center} {width} {height}\n")
                        
            if bird_boxes:
                # Decide train/val split (80/20)
                is_val = random.random() < 0.2
                img_dest_dir = VAL_IMG_DIR if is_val else TRAIN_IMG_DIR
                lbl_dest_dir = VAL_LBL_DIR if is_val else TRAIN_LBL_DIR
                
                new_img_name = f"unknown_scraped_{img_idx}{os.path.splitext(file)[1]}"
                new_lbl_name = f"unknown_scraped_{img_idx}.txt"
                
                shutil.copy(img_path, os.path.join(img_dest_dir, new_img_name))
                
                with open(os.path.join(lbl_dest_dir, new_lbl_name), "w") as f:
                    f.writelines(bird_boxes)
                    
                img_idx += 1
                
    print(f"Successfully added {img_idx} unknown birds to the dataset!")
    
    # Cleanup downloads
    try:
        shutil.rmtree(DOWNLOAD_DIR)
    except:
        pass

if __name__ == '__main__':
    main()
