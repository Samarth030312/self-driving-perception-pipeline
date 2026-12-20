import os
import cv2
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

# --- CONFIGURATION (UPDATED FOR YOUR LEGION) ---
SUPPORTED_VIDEO_EXT = [".mp4", ".avi", ".h264", ".mov", ".mkv"]

# Your actual source directory
DEFAULT_INPUT_DIR = Path.home() / "datasets/raw_videos"

# Your target output directory (keeps things organized)
DEFAULT_OUTPUT_DIR = Path.home() / "datasets/frames"


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_metadata(output_dir: Path, metadata: dict):
    """Saves the extraction metadata to a JSON file for lineage tracking."""
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)


def extract_with_opencv(video_path: Path, output_dir: Path, target_fps: int):
    """
    Primary extraction method. Preserves timestamps for synchronization.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return False

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30  # Fallback assumption

    # Calculate frame hop to match target FPS
    if target_fps > video_fps:
        print(f"[WARN] Target FPS ({target_fps}) > Video FPS ({video_fps}). Clamping.")
        target_fps = video_fps
    
    frame_interval = max(1, int(round(video_fps / target_fps)))
    
    frame_count = 0
    saved_count = 0
    
    # Metadata structure
    metadata = {
        "source_video": video_path.name,
        "original_fps": video_fps,
        "extraction_fps": target_fps,
        "extracted_at": datetime.now().isoformat(),
        "frames": []
    }

    print(f"[INFO] OpenCV Extracting: {video_path.name} @ {target_fps} FPS")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            filename = f"frame_{saved_count:06d}.jpg"
            save_path = output_dir / filename
            
            cv2.imwrite(str(save_path), frame)
            
            metadata["frames"].append({
                "file": filename,
                "timestamp_ms": timestamp_ms
            })
            saved_count += 1

        frame_count += 1

    cap.release()
    save_metadata(output_dir, metadata)
    return True


def extract_with_ffmpeg(video_path: Path, output_dir: Path, fps: int):
    """
    Fallback method. Robust but loses per-frame timestamp metadata.
    """
    print(f"[INFO] FFmpeg Fallback: {video_path.name}")
    
    output_pattern = output_dir / "frame_%06d.jpg"
    
    cmd = [
        "ffmpeg",
        "-y",               # Overwrite output
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-q:v", "2",        # High quality JPEG
        str(output_pattern)
    ]

    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
        
        metadata = {
            "source_video": video_path.name,
            "method": "ffmpeg_fallback",
            "extraction_fps": fps,
            "extracted_at": datetime.now().isoformat(),
            "note": "Timestamps not available due to FFmpeg fallback"
        }
        save_metadata(output_dir, metadata)
        return True
    except subprocess.CalledProcessError:
        return False


def process_video(video_path: Path, frames_root: Path, fps: int):
    video_name = video_path.stem
    output_dir = frames_root / video_name
    ensure_dir(output_dir)

    # Try OpenCV first (Preferred for metadata)
    success = extract_with_opencv(video_path, output_dir, fps)

    # Fallback to FFmpeg if OpenCV fails
    if not success:
        print("[WARN] OpenCV failed → using FFmpeg fallback")
        success = extract_with_ffmpeg(video_path, output_dir, fps)

    if success:
        print(f"[DONE] Saved to: {output_dir}")
    else:
        print(f"[FAIL] Could not process {video_path.name}")


def main():
    parser = argparse.ArgumentParser(description="OdyssiX Dataset Extractor")
    
    parser.add_argument("--input_dir", type=str, default=str(DEFAULT_INPUT_DIR),
                       help=f"Directory containing raw videos (Default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR),
                       help=f"Root directory for output frames (Default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--fps", type=int, default=10,
                       help="Target frames per second to extract (Default: 10)")

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        print(f"      Please check: {input_dir}")
        return

    ensure_dir(output_dir)

    # Find videos
    video_files = []
    for ext in SUPPORTED_VIDEO_EXT:
        video_files.extend(input_dir.glob(f"*{ext}"))

    if not video_files:
        print(f"[WARN] No videos found in {input_dir}")
        return

    print(f"Found {len(video_files)} videos. Starting extraction...")
    
    for video in video_files:
        process_video(video, output_dir, args.fps)

    print("[SUCCESS] All videos processed.")


if __name__ == "__main__":
    main()
