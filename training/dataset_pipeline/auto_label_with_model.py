#!/usr/bin/env python3
"""
auto_label_with_model.py — BFMC-Safe Automated YOLO Labeling
============================================================

Runs current model on frames → YOLO labels.
Filters + remaps classes to BFMC competition class space.
Flags low-confidence frames for manual review.

Team OdyssiX — BFMC 2026
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import List, Dict, Optional

import yaml


# -----------------------------------------------------------
# BFMC CLASS LOADING
# -----------------------------------------------------------

def load_bfmc_classes(yaml_path: Path) -> Dict[str, int]:
    """
    Returns mapping:
        class_name -> class_id
    """
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    return {v: int(k) for k, v in data["names"].items()}


# -----------------------------------------------------------
# MAIN AUTO LABEL
# -----------------------------------------------------------

def auto_label(
    images_dir: str,
    output_dir: str,
    weights: str,
    conf: float = 0.3,
    review_thresh: float = 0.6,
    imgsz: int = 640,
    class_config: Optional[str] = None,
) -> dict:

    from ultralytics import YOLO

    images = Path(images_dir)
    out = Path(output_dir)

    labels = out / "labels"
    review = out / "review"

    labels.mkdir(parents=True, exist_ok=True)
    review.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights)

    # ---------------------------
    # Load BFMC Class Map
    # ---------------------------
    bfmc_class_map = None
    if class_config:
        bfmc_class_map = load_bfmc_classes(Path(class_config))
        print(f"[BFMC] Loaded {len(bfmc_class_map)} BFMC classes")

    # ---------------------------
    # Gather Images
    # ---------------------------
    exts = {".jpg", ".jpeg", ".png"}
    files = sorted(f for f in images.iterdir() if f.suffix.lower() in exts)

    stats = {
        "total": len(files),
        "labeled": 0,
        "empty": 0,
        "review": 0,
        "detections": 0,
        "classes": {},
        "filtered_out": 0,
    }

    # ---------------------------
    # Inference Loop
    # ---------------------------
    for idx, img_path in enumerate(files):

        results = model.predict(
            str(img_path),
            imgsz=imgsz,
            conf=conf,
            verbose=False,
        )

        boxes = results[0].boxes

        # Empty case
        if len(boxes) == 0:
            (labels / f"{img_path.stem}.txt").touch()
            stats["empty"] += 1
            continue

        img_h, img_w = results[0].orig_shape
        max_conf = float(boxes.conf.max())

        lines: List[str] = []

        for box in boxes:

            model_cid = int(box.cls)
            model_name = model.names.get(model_cid, f"c{model_cid}")

            # ---------------------------
            # BFMC FILTER + REMAP
            # ---------------------------
            if bfmc_class_map:
                if model_name not in bfmc_class_map:
                    stats["filtered_out"] += 1
                    continue
                cid = bfmc_class_map[model_name]
            else:
                cid = model_cid

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            cx = (x1 + x2) / 2.0 / img_w
            cy = (y1 + y2) / 2.0 / img_h
            bw = (x2 - x1) / img_w
            bh = (y2 - y1) / img_h

            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            stats["classes"][model_name] = stats["classes"].get(model_name, 0) + 1
            stats["detections"] += 1

        # If everything filtered out → treat as empty
        if len(lines) == 0:
            (labels / f"{img_path.stem}.txt").touch()
            stats["empty"] += 1
            continue

        lbl_path = labels / f"{img_path.stem}.txt"
        lbl_path.write_text("\n".join(lines) + "\n")

        stats["labeled"] += 1

        # Low confidence review bucket
        if max_conf < review_thresh:
            shutil.copy2(img_path, review / img_path.name)
            shutil.copy2(lbl_path, review / lbl_path.name)
            stats["review"] += 1

        if (idx + 1) % 200 == 0:
            print(f"  {idx+1}/{len(files)}")

    # ---------------------------
    # Save Stats
    # ---------------------------
    (out / "label_stats.json").write_text(json.dumps(stats, indent=2))

    print("\n[label summary]")
    print(f" labeled      : {stats['labeled']}")
    print(f" empty        : {stats['empty']}")
    print(f" review       : {stats['review']}")
    print(f" filtered_out : {stats['filtered_out']}")

    for c, n in sorted(stats["classes"].items()):
        print(f"  {c:18s}: {n}")

    return stats


# -----------------------------------------------------------
# CLI
# -----------------------------------------------------------

def main() -> int:

    p = argparse.ArgumentParser()

    p.add_argument("--images", required=True)
    p.add_argument("--output", default="./auto_labels")
    p.add_argument("--weights", required=True)
    p.add_argument("--class-config", default=None)

    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--review-threshold", type=float, default=0.6)
    p.add_argument("--imgsz", type=int, default=640)

    args = p.parse_args()

    auto_label(
        args.images,
        args.output,
        args.weights,
        args.conf,
        args.review_threshold,
        args.imgsz,
        args.class_config,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
