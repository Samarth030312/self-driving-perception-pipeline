# 03 — Deployment: ONNX → TensorRT → Jetson C++ node

Training gives a PyTorch `best.pt`. The car does not run PyTorch — it runs a **TensorRT engine** behind a
C++ ROS 2 node. Two conversions and two nodes stand between them.

## Step 1 — export to ONNX (`trt_engine_builder/export_onnx.py`)

```bash
python3 export_onnx.py --weights best.pt --output yolov8n.onnx --imgsz 640 --opset 17
```

Deliberate choices in the script:

- **opset 17**, `simplify=True` — a clean, fused graph TensorRT can parse without custom plugins.
- **`half=False` — exported in FP32 on purpose.** Precision is reduced *later*, by the TensorRT builder,
  not at ONNX export. Exporting FP16 ONNX makes the engine build numerically unstable; FP32-in → FP16
  engine-out is the reliable path.

## Step 2 — build the FP16 engine (`trt_engine_builder/build_engine_fp16.py`)

```bash
python3 build_engine_fp16.py --onnx yolov8n.onnx --output yolov8n_fp16.engine --workspace 1.0
```

- Explicit-batch network, one optimization profile, `WORKSPACE = 1 GB`.
- `FP16` is enabled only when `builder.platform_has_fast_fp16` — i.e. the Jetson’s GPU actually has fast
  FP16 units, which it does. FP16 ≈ **half the latency** of FP32 with negligible mAP loss for this task.
- **The engine is hardware-specific.** It must be built *on the Jetson* (or an identical TensorRT/CUDA/GPU
  combo). An engine built elsewhere will refuse to load. That is why this repo ships the **ONNX**
  (`models/yolov8n_deployed.onnx`) and the build script, not a prebuilt `.engine`.
- Inspect/benchmark with `inspect_engine_bindings.py` and `benchmark_engine.py`.

## Step 3 — preprocessing node (`image_preprocessor_cpp`)

Subscribes `/camera/camera/color/image_raw` (1280×720), publishes `/perception/image_preprocessed`.
A single **CUDA kernel** fuses the two expensive operations — resize to 360×640 **and** BGR→Lab, keeping
the **L** channel the model was trained on — then moves the output buffer downstream with no copy. This
stage was profiled as the bottleneck, so it is the one that got a hand-written GPU kernel rather than an
OpenCV CPU path.

## Step 4 — detection node (`object_detection_cpp`)

- Loads the engine via the `TrtEngine` wrapper, **warms it up** (`warmup_runs`) so the first real frame
  isn’t paying JIT/allocation cost.
- Runs inference per preprocessed frame, decodes boxes, applies confidence + NMS, publishes
  `bfmc_msgs/ObjectArray` on `/perception/objects`.
- **Safety plumbing:** `stale_threshold_s` drops frames older than 100 ms; `min_period_s` rate-limits so a
  burst can’t flood the planner; a `health_monitor` tracks liveness; QoS is set RELIABLE to match the
  RealSense publisher (a mismatch once silently blocked `camera_info`, documented in the node’s comments).

## The latency budget, in one line

`camera → CUDA preprocess → TensorRT FP16 inference → NMS → publish`. Every stage was chosen to keep this
under the control loop’s period so detections are never the thing that stalls the car — the failure mode
the companion [rosbag-lab](https://github.com/Samarth030312/self-driving-rosbag-lab) analysis chased down.
