#!/usr/bin/env python3
"""
manual_review_helper.py — OdyssiX BFMC Label Reviewer
=====================================================
OpenCV GUI review tool for BFMC dataset validation.

Non-destructive:
Accept → Copies image + label
Reject → Does nothing
Skip → Does nothing

Team OdyssiX — BFMC 2026
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import List

import cv2

# =========================================================
# BFMC FULL CLASS MAP
# =========================================================

NAMES = {
    0: "car",
    1: "crosswalk",
    2: "highway_entry",
    3: "highway_exit",
    4: "no_entry",
    5: "onewayroad",
    6: "parking",
    7: "pedestrian",
    8: "priority",
    9: "roadblock",
    10: "roundabout",
    11: "stop",
    12: "trafficlight",
}

COLORS = {
    cid: ((cid * 37) % 255, (cid * 17) % 255, (cid * 67) % 255)
    for cid in NAMES.keys()
}


# =========================================================
# LABEL LOADER
# =========================================================

def load_labels(path: Path, w: int, h: int) -> List[dict]:
    if not path.exists():
        return []

    labels = []

    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue

        try:
            cid = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
        except:
            continue

        x1 = int((cx - bw/2) * w)
        y1 = int((cy - bh/2) * h)
        x2 = int((cx + bw/2) * w)
        y2 = int((cy + bh/2) * h)

        labels.append({
            "class_id": cid,
            "bbox": [x1, y1, x2, y2],
        })

    return labels


# =========================================================
# REVIEW LOOP
# =========================================================

def review(review_dir: str, accepted_dir: str) -> dict:

    rev = Path(review_dir)
    acc = Path(accepted_dir)

    (acc / "images").mkdir(parents=True, exist_ok=True)
    (acc / "labels").mkdir(parents=True, exist_ok=True)

    files = sorted(
        f for f in rev.iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not files:
        print("[review] No images found")
        return {"total": 0}

    stats = {"total": len(files), "accepted": 0, "rejected": 0, "skipped": 0}

    print(f"[review] {len(files)} images")
    print("Controls → A=Accept  R=Reject  S=Skip  Q=Quit")

    for idx, img_path in enumerate(files):

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        lbl_path = rev / f"{img_path.stem}.txt"
        labels = load_labels(lbl_path, w, h)

        vis = img.copy()

        # Draw boxes
        for lb in labels:
            x1, y1, x2, y2 = lb["bbox"]
            cid = lb["class_id"]

            color = COLORS.get(cid, (255, 255, 255))
            name = NAMES.get(cid, f"class_{cid}")

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                vis, name,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 1
            )

        # Overlay info
        cv2.putText(
            vis,
            f"[{idx+1}/{len(files)}] {img_path.name}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.putText(
            vis,
            f"Boxes: {len(labels)}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (200, 255, 200), 2
        )

        cv2.imshow("OdyssiX BFMC Reviewer", vis)

        key = cv2.waitKey(0) & 0xFF

        if key == ord("a"):
            shutil.copy2(img_path, acc / "images" / img_path.name)
            if lbl_path.exists():
                shutil.copy2(lbl_path, acc / "labels" / lbl_path.name)
            stats["accepted"] += 1

        elif key == ord("r"):
            stats["rejected"] += 1

        elif key == ord("s"):
            stats["skipped"] += 1

        elif key == ord("q"):
            break

    cv2.destroyAllWindows()

    (acc / "review_stats.json").write_text(json.dumps(stats, indent=2))

    print(
        f"[review] accepted={stats['accepted']} "
        f"rejected={stats['rejected']} "
        f"skipped={stats['skipped']}"
    )

    return stats


# =========================================================
# ENTRYPOINT
# =========================================================

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--review-dir", required=True)
    p.add_argument("--accepted", default="./reviewed_dataset")
    args = p.parse_args()

    review(args.review_dir, args.accepted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
