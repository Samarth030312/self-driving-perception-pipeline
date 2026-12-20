#!/usr/bin/env python3
"""
retrain_model_weekly.py — OdyssiX BFMC Weekly Retrain Orchestrator
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path


# -------------------------------------------------
# DATASET UTILITIES
# -------------------------------------------------
def count_samples(dataset_root: Path) -> dict:
    exts = {".jpg", ".jpeg", ".png"}

    train_dir = dataset_root / "images" / "train"
    val_dir = dataset_root / "images" / "val"

    train = len([f for f in train_dir.iterdir() if f.suffix.lower() in exts]) if train_dir.exists() else 0
    val = len([f for f in val_dir.iterdir() if f.suffix.lower() in exts]) if val_dir.exists() else 0

    return {"train": train, "val": val}


# -------------------------------------------------
# MAIN RETRAIN LOGIC
# -------------------------------------------------
def retrain(
    dataset: str,
    baseline: str | None,
    output: str,
    epochs: int = 100,
    batch: int = 16,
    device: str = "0",
) -> dict:

    from ultralytics import YOLO

    ds = Path(dataset)
    out = Path(output)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # BFMC DATASET VALIDATION
    # -------------------------------------------------
    dataset_yaml = ds / "dataset.yaml"

    required = [
        ds / "images" / "train",
        ds / "images" / "val",
        ds / "labels" / "train",
        ds / "labels" / "val",
        dataset_yaml,
    ]

    missing = [p for p in required if not p.exists()]
    if missing:
        print("[retrain] Missing required paths:")
        for m in missing:
            print("   ", m)
        return {"status": "FAILED", "reason": "dataset_incomplete"}

    counts = count_samples(ds)

    print(f"\n[retrain] Dataset Summary")
    print(f"  Train images : {counts['train']}")
    print(f"  Val images   : {counts['val']}")
    print(f"  Dataset YAML : {dataset_yaml}")

    # -------------------------------------------------
    # MODEL LOAD
    # -------------------------------------------------
    if baseline and Path(baseline).exists():
        print(f"[retrain] Using baseline weights: {baseline}")
        model = YOLO(baseline)
    else:
        print("[retrain] Baseline missing → using yolov8n.pt")
        model = YOLO("yolov8n.pt")

    # -------------------------------------------------
    # TRAIN
    # -------------------------------------------------
    print("\n[retrain] Starting training...")

    t0 = time.time()

    model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=640,
        device=device,
        project=str(run_dir),
        name="train",
        exist_ok=True,
        patience=20,
        val=True,
    )

    train_time = time.time() - t0

    best_weights = run_dir / "train" / "weights" / "best.pt"

    if not best_weights.exists():
        return {"status": "FAILED", "reason": "no_best_weights"}

    # -------------------------------------------------
    # EVALUATE NEW MODEL
    # -------------------------------------------------
    print("\n[retrain] Evaluating new model...")

    new_model = YOLO(str(best_weights))
    new_results = new_model.val(data=str(dataset_yaml), imgsz=640, device=device)
    new_map50 = float(new_results.box.map50)

    # -------------------------------------------------
    # EVALUATE BASELINE
    # -------------------------------------------------
    baseline_map50 = 0.0

    if baseline and Path(baseline).exists():
        base_results = YOLO(baseline).val(data=str(dataset_yaml), imgsz=640, device=device)
        baseline_map50 = float(base_results.box.map50)

    improved = new_map50 > baseline_map50
    delta = new_map50 - baseline_map50

    # -------------------------------------------------
    # REPORT
    # -------------------------------------------------
    report = {
        "status": "SUCCESS",
        "timestamp": ts,
        "train_time_s": train_time,
        "train_images": counts["train"],
        "val_images": counts["val"],
        "new_map50": new_map50,
        "baseline_map50": baseline_map50,
        "delta": delta,
        "improved": improved,
        "weights": str(best_weights),
    }

    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 50)
    print(f"New mAP@50     : {new_map50:.4f}")
    print(f"Baseline mAP@50: {baseline_map50:.4f}")
    print(f"Delta          : {delta:+.4f}")
    print(f"Improved       : {'YES ✓' if improved else 'NO ✗'}")

    # -------------------------------------------------
    # DEPLOY IF BETTER
    # -------------------------------------------------
    if improved:
        deploy_path = out / "best_latest.pt"
        shutil.copy2(best_weights, deploy_path)
        print(f"[retrain] Deployed new best → {deploy_path}")

    return report


# -------------------------------------------------
# CLI
# -------------------------------------------------
def main() -> int:

    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--baseline", default=None)
    p.add_argument("--output", default="~/models/weekly")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")

    args = p.parse_args()

    output = str(Path(args.output).expanduser())

    r = retrain(
        dataset=args.dataset,
        baseline=args.baseline,
        output=output,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
    )

    return 0 if r.get("status") == "SUCCESS" else 1


if __name__ == "__main__":
    sys.exit(main())
