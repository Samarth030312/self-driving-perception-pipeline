# Self-driving perception pipeline — BFMC YOLOv8 → TensorRT → Jetson

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![YOLOv8](https://img.shields.io/badge/model-YOLOv8-blue)
![TensorRT](https://img.shields.io/badge/deploy-TensorRT%20FP16-76B900)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E)

The **complete object-detection stack** that ran on our autonomous 1/10-scale car for the Bosch Future
Mobility Challenge (Team OdyssiX): how the model was **trained on a workstation**, **exported to ONNX**,
**compiled to a TensorRT FP16 engine**, and **served by a C++ ROS 2 node on an NVIDIA Jetson** reading the
camera in real time. This is the perception companion to the data-analysis repo
[`self-driving-rosbag-lab`](https://github.com/Samarth030312/self-driving-rosbag-lab).

It is meant to be read from first principles: every stage is documented, the real code is here, and the
training is reproducible on an HPC cluster with one command.

## The pipeline, end to end

```mermaid
flowchart LR
  A["raw track video"] --> B["frame extraction"]
  B --> C["auto-label + manual review (13 classes)"]
  C --> D["YOLO dataset (train/val/test)"]
  D --> E["train YOLOv8 (workstation / HPC H100)"]
  E --> F["best.pt"]
  F --> G["export ONNX"]
  G --> H["build TensorRT FP16 engine (on Jetson)"]
  H --> I["object_detection_cpp node"]
  J["camera"] --> K["image_preprocessor_cpp"]
  K --> I
  I --> L["/perception detections -> planning"]
```

## The 13 classes

`car · crosswalk · highway_entry · highway_exit · no_entry · onewayroad · parking · pedestrian ·
priority · roadblock · roundabout · stop · trafficlight`

## What was actually used (ground truth)

| Stage | Choice | Where |
|---|---|---|
| Model | **YOLOv8n** (nano), pretrained | `training/configs/as_done_args.yaml` |
| Training | 50 epochs, batch 16, imgsz 640, default augmentation | same |
| Dataset | 18,632 images, 13 classes | `training/dataset_pipeline/` built it |
| Export | ONNX (opset simplified) → **FP16 TensorRT engine** | `training/trt_engine_builder/` |
| Runtime | C++ ROS 2 node, TensorRT, on Jetson | `inference/object_detection_cpp/` |
| Deployed model | `yolov8n_fp16.engine` (12 MB ONNX included here) | `models/yolov8n_deployed.onnx` |

## Repository layout

```
training/
  dataset_pipeline/     frame extraction, auto-label, quality checks, YOLO prep, weekly retrain
  trt_engine_builder/   ONNX export, FP16 engine build, benchmark, binding inspection
  configs/              as_done_args.yaml (exact training config), data + class yamls
inference/
  object_detection_cpp/ TensorRT inference node (trt_engine.cpp, health_monitor.cpp, ...)
  image_preprocessor_cpp/ camera pre-processing node
hpc/
  run_cv_train.slurm    reproduce the baseline + run the sweep on an H100
models/
  yolov8n_deployed.onnx the ONNX that was compiled for the car
docs/                   first-principles walkthrough of every stage
```

## Two branches on purpose

- **`main`** — *what was actually done*: the real pipeline, the as-done config, the deployed model.
- **`alternatives`** — *what we'd do differently*: a hyperparameter sweep (bigger backbones, higher
  resolution, cosine LR, stronger augmentation) with a head-to-head results table, so the engineering
  trade-offs are explicit rather than folklore.

## Quick start

- **Reproduce training** → see [`docs/04_hpc_training.md`](docs/04_hpc_training.md) (one `sbatch`).
- **Understand the deployment** → [`docs/03_tensorrt_deployment.md`](docs/03_tensorrt_deployment.md).
- **Rebuild the dataset** → [`docs/01_dataset_pipeline.md`](docs/01_dataset_pipeline.md).

> Note on data: the image dataset itself is **not** committed (size + third-party sources). The code to
> build it is here, and the class/split definitions are in `training/configs/`.
