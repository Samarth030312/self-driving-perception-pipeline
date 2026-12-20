# 01 — Dataset pipeline (how 18,632 labelled images were made)

A detector is only as good as its data. The whole dataset was built by the scripts in
[`training/dataset_pipeline/`](../training/dataset_pipeline/), in this order:

| Step | Script | What it does |
|---|---|---|
| 1 | `extract_video_frames.py` | pull frames from recorded track video at a chosen stride |
| 2 | `auto_label_with_model.py` | pre-label frames with an existing YOLO model (bootstraps labels) |
| 3 | `manual_review_helper.py` | human correction of the auto-labels — the slow, essential step |
| 4 | `dataset_quality_checker.py` | catch empty labels, out-of-range boxes, class imbalance |
| 5 | `prepare_yolo_dataset.py` | split 80/10/10 train/val/test (seed 42), lay out `images/` + `labels/` |
| — | `retrain_model_weekly.py` | orchestrates a periodic retrain as new data arrives |
| — | `export_deployment_model.py` | one-shot `best.pt` → ONNX → engine hand-off to deployment |

## The YOLO layout it produces

```
yolo_dataset/
  images/{train,val,test}/*.jpg
  labels/{train,val,test}/*.txt     # one line per box: <class> <cx> <cy> <w> <h>  (normalised)
  bfmc.yaml                         # path + splits + 13 class names
```

Each label file is the YOLO format: one row per object, class index then box centre/size normalised to
[0,1]. The class indices are fixed by [`bfmc_classes.yaml`](../training/configs/bfmc_classes.yaml) — never
reorder them, or every label silently points at the wrong class.

## Why auto-label then review

Hand-drawing 27k+ boxes from scratch is infeasible. Bootstrapping with a model and *correcting* is an order
of magnitude faster, and the quality checker (step 4) is what keeps the bootstrap’s mistakes from
compounding. The honest limitation: classes the bootstrap model rarely saw (`roadblock`, `highway_*`) get
fewer, noisier labels — which is exactly where accuracy is weakest. That is a data-volume gap, addressed in
[06_what_wed_do_differently.md](06_what_wed_do_differently.md).

## Rebuilding it

```bash
python3 dataset_pipeline/extract_video_frames.py --video <clip> --out frames/ --stride 5
python3 dataset_pipeline/auto_label_with_model.py --frames frames/ --weights yolov8n.pt
python3 dataset_pipeline/prepare_yolo_dataset.py --frames_root frames/ --yolo_root yolo_dataset/ \
        --train_ratio 0.8 --val_ratio 0.1 --seed 42
```

The raw images are **not** committed (size + third-party sources); this pipeline regenerates the dataset
from source video.
