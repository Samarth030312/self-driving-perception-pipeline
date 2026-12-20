# 02 — Training (what was actually done)

## The as-done configuration

The model that ran on the car was a **YOLOv8n** fine-tuned from COCO-pretrained weights. The exact config
is preserved verbatim in [`training/configs/as_done_args.yaml`](../training/configs/as_done_args.yaml).
The decisions that matter:

| Parameter | Value | Why it matters |
|---|---|---|
| `model` | `yolov8n.pt` | nano backbone — smallest/fastest, chosen for Jetson real-time budget |
| `epochs` | 50 | enough for a 13-class, ~18k-image set to converge |
| `imgsz` | 640 | standard; small signs are near the resolution floor here |
| `batch` | 16 | fit workstation GPU memory |
| `optimizer` | `auto` | ultralytics picks SGD/AdamW + LR by dataset size |
| `lr0 / lrf` | 0.01 / 0.01 | default one-cycle schedule (not cosine) |
| augmentation | default | mosaic 1.0, fliplr 0.5, HSV jitter, erasing 0.4; **no** mixup/copy-paste |
| `close_mosaic` | 10 | turn mosaic off for the last 10 epochs to stabilise |

Dataset: **18,632 images, 13 classes**, split **80/10/10** train/val/test (seed 42) by
`prepare_yolo_dataset.py`. Class list in [`training/configs/bfmc_classes.yaml`](../training/configs/bfmc_classes.yaml).

## Reproduce it

Locally (needs ultralytics + a CUDA GPU):

```bash
yolo detect train model=yolov8n.pt data=training/configs/bfmc_data.yaml \
     epochs=50 imgsz=640 batch=16 seed=0
```

On the HPC cluster (recommended — see [04_hpc_training.md](04_hpc_training.md)):

```bash
sbatch hpc/run_cv_train.slurm      # reproduces this baseline + runs the sweep
```

## Reading training output

YOLOv8 writes `runs/<name>/results.csv` (per-epoch loss + mAP), `weights/best.pt` and `weights/last.pt`,
plus confusion matrix and PR-curve plots. The metrics that decide quality:

- **mAP50-95** — the headline; mean average precision averaged over IoU 0.5→0.95. Higher is better.
- **mAP50** — looser (IoU 0.5); good for "did we find the object at all".
- **precision / recall** — false-positive vs missed-detection balance; for a car, missing a `stop` or
  `pedestrian` (recall) is worse than a spurious box, so recall on those classes is watched closely.

Per-class mAP matters more than the mean here: `pedestrian`, `stop`, `crosswalk` carry the safety weight;
`roadblock` and `highway_*` are rarer and typically the weakest, which is a labelling-volume problem, not
a model problem — see [06_what_wed_do_differently.md](06_what_wed_do_differently.md).
