import shutil
import random
import argparse
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURATION ---
DEFAULT_FRAMES_ROOT = Path.home() / "datasets/frames"
DEFAULT_YOLO_ROOT = Path.home() / "datasets/yolo_dataset"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def collect_all_frames(frames_root: Path):
    image_list = []
    
    # 1. Check for loose files
    root_images = [f for f in frames_root.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS]
    for img in root_images:
        image_list.append((img, "root"))
        
    # 2. Check for subfolders
    subfolders = [f for f in frames_root.iterdir() if f.is_dir()]
    for video_folder in subfolders:
        for file_path in video_folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS:
                image_list.append((file_path, video_folder.name))

    return image_list

def copy_images(image_list, dst_dir, description):
    for img_path, source_folder_name in tqdm(image_list, desc=description):
        # Unique name: folder_filename.jpg
        unique_name = f"{source_folder_name}_{img_path.name}"
        destination = dst_dir / unique_name
        shutil.copy2(img_path, destination)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames_root", type=str, default=str(DEFAULT_FRAMES_ROOT))
    parser.add_argument("--yolo_root", type=str, default=str(DEFAULT_YOLO_ROOT))
    
    # SPLIT RATIOS (Must add up to 1.0)
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Train set ratio (e.g., 0.8)")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set ratio (e.g., 0.1)")
    # Test ratio is calculated automatically as whatever is left
    
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    frames_root = Path(args.frames_root)
    yolo_root = Path(args.yolo_root)
    
    # 1. SAFETY WIPE SUGGESTION
    if yolo_root.exists():
        print(f"[WARN] Output folder {yolo_root} already exists.")
        print("       Recommend: rm -rf ~/datasets/yolo_dataset")

    # Create 3 directories
    ensure_dir(yolo_root / "images" / "train")
    ensure_dir(yolo_root / "images" / "val")
    ensure_dir(yolo_root / "images" / "test")  # <--- NEW

    print(f"[INFO] Scanning {frames_root}...")
    all_images = collect_all_frames(frames_root)
    
    if not all_images:
        print("[ERROR] No images found!")
        return

    total_images = len(all_images)
    print(f"[INFO] Total images: {total_images}")

    # Shuffle
    random.seed(args.seed)
    random.shuffle(all_images)
    
    # Calculate Split Indices
    train_end = int(total_images * args.train_ratio)
    val_end = int(total_images * (args.train_ratio + args.val_ratio))
    
    # Slicing the list
    train_set = all_images[:train_end]
    val_set = all_images[train_end:val_end]
    test_set = all_images[val_end:]  # <--- NEW

    print(f"       Train: {len(train_set)} ({args.train_ratio*100:.0f}%)")
    print(f"       Val:   {len(val_set)} ({args.val_ratio*100:.0f}%)")
    print(f"       Test:  {len(test_set)} ({(1.0 - args.train_ratio - args.val_ratio)*100:.0f}%)")

    # Copying
    copy_images(train_set, yolo_root / "images" / "train", "Train Set")
    copy_images(val_set, yolo_root / "images" / "val", "Val Set")
    copy_images(test_set, yolo_root / "images" / "test", "Test Set")

    # Generate Updated YAML
    with open(yolo_root / "dataset.yaml", "w") as f:
        f.write(f"path: {yolo_root}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")  # <--- NEW
        f.write("\n# Classes\n")
        f.write("nc: 1\n")
        f.write("names: ['object']\n")

    print(f"\n[SUCCESS] 3-Way Split Dataset Ready.")

if __name__ == "__main__":
    main()
