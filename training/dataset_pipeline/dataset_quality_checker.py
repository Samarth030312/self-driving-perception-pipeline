#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
import cv2


def check(images_dir, labels_dir, class_names, expected_res=None):

    images = Path(images_dir)
    labels = Path(labels_dir)

    num_classes = len(class_names)

    exp_w = exp_h = None
    if expected_res:
        exp_w, exp_h = map(int, expected_res.split("x"))

    report = {
        "total_images": 0,
        "total_annotations": 0,
        "class_dist": {c: 0 for c in class_names},
        "corrupt": [],
        "missing_labels": [],
        "empty_labels": [],
        "label_errors": [],
        "wrong_res": [],
    }

    img_files = sorted(list(images.glob("*.jpg")) +
                       list(images.glob("*.png")))

    report["total_images"] = len(img_files)

    for img_path in img_files:

        img = cv2.imread(str(img_path))
        if img is None:
            report["corrupt"].append(img_path.name)
            continue

        h, w = img.shape[:2]

        if exp_w and exp_h and (w != exp_w or h != exp_h):
            report["wrong_res"].append(img_path.name)

        label_path = labels / f"{img_path.stem}.txt"

        if not label_path.exists():
            report["missing_labels"].append(img_path.name)
            continue

        text = label_path.read_text().strip()

        if not text:
            report["empty_labels"].append(img_path.name)
            continue

        for line in text.splitlines():

            parts = line.split()
            if len(parts) != 5:
                report["label_errors"].append(label_path.name)
                continue

            cid = int(parts[0])

            if cid < 0 or cid >= num_classes:
                report["label_errors"].append(label_path.name)
                continue

            report["class_dist"][class_names[cid]] += 1
            report["total_annotations"] += 1

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--images", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--expected-resolution", default="640x640")
    parser.add_argument("--json", default=None)

    args = parser.parse_args()

    class_names = [
        "car","crosswalk","highway_entry","highway_exit","no_entry",
        "onewayroad","parking","pedestrian","priority","roadblock",
        "roundabout","stop","trafficlight"
    ]

    r = check(
        args.images,
        args.labels,
        class_names,
        args.expected_resolution
    )

    print("\n===== DATASET QUALITY REPORT =====")
    print("Images:", r["total_images"])
    print("Annotations:", r["total_annotations"])
    print("Missing labels:", len(r["missing_labels"]))
    print("Empty labels:", len(r["empty_labels"]))
    print("Corrupt:", len(r["corrupt"]))
    print("Wrong resolution:", len(r["wrong_res"]))
    print("Label errors:", len(r["label_errors"]))

    print("\nClass Distribution:")
    for k,v in r["class_dist"].items():
        print(f"{k:15s}: {v}")

    if args.json:
        with open(args.json,"w") as f:
            json.dump(r,f,indent=2)


if __name__ == "__main__":
    main()
