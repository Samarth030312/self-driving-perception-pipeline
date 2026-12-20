# 00 — Overview: how a camera frame becomes a driving decision

This repo covers the **perception** half of the car: turning pixels into labelled objects the planner can
act on. The chain has two halves — an **offline** half (build a model) and an **online** half (run it on
the car).

## Offline: make the model

1. **Extract frames** from recorded track video (`dataset_pipeline/extract_video_frames.py`).
2. **Label** them across the 13 BFMC classes — auto-label with an existing model, then human review
   (`auto_label_with_model.py`, `manual_review_helper.py`, `dataset_quality_checker.py`).
3. **Assemble** a YOLO dataset split 80/10/10 train/val/test (`prepare_yolo_dataset.py`, seed 42).
4. **Train** YOLOv8 (`hpc/run_cv_train.slurm` or locally). Output: `best.pt`.
5. **Export** `best.pt` → ONNX (opset 17, FP32) → **TensorRT FP16 engine** (`trt_engine_builder/`).

## Online: run it on the car (Jetson)

```mermaid
flowchart LR
  CAM["RealSense camera<br/>/camera/camera/color/image_raw<br/>1280x720"] --> PRE
  PRE["image_preprocessor_cpp<br/>CUDA resize -> 360x640 + BGR->Lab L"] --> |"/perception/image_preprocessed"| DET
  DET["object_detection_cpp<br/>TensorRT FP16 engine"] --> |"/perception/objects (ObjectArray)"| PLAN["planning / tracker"]
```

Two nodes, both C++ for latency:

- **`image_preprocessor_cpp`** — a **CUDA kernel** fuses the expensive resize (1280×720 → 360×640) with a
  BGR→Lab colour-space conversion (the model consumes the **L** channel), then hands the buffer downstream
  by moving a `unique_ptr` (zero-copy). This is the slow stage, so it is the one that was GPU-accelerated.
- **`object_detection_cpp`** — wraps the TensorRT engine (`TrtEngine`): warms it up, runs inference on each
  preprocessed frame, applies confidence/NMS, and publishes a `bfmc_msgs/ObjectArray` on
  `/perception/objects`. It is rate-limited (`min_period_s`) and carries a `health_monitor` plus staleness
  guards so a stalled camera can’t feed the planner old detections.

## Why this shape

- **TensorRT FP16** because the Jetson must run detection in real time inside the control budget; FP16
  roughly halves latency versus FP32 with negligible accuracy loss for this task.
- **C++ not Python** on the car for deterministic, low-latency execution and zero-copy message passing.
- **CUDA preprocessing** because, profiled, the resize/colour-convert dominated — see the
  [CUDA-from-first-principles](../docs/03_tensorrt_deployment.md) reasoning in deployment.

The remaining docs walk each stage with the exact commands and parameters that were used.
