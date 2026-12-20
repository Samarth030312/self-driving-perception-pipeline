# 06 — What we'd do differently (the `alternatives` branch)

The shipped model (YOLOv8n, 50 epochs, 640, default aug) was the **right call under the constraint**:
real-time inference on a Jetson. But "fast enough" and "as accurate as it could be" are different questions.
The `alternatives` branch runs a sweep to answer the second one honestly. Rationale per experiment:

| Experiment | Hypothesis | Risk |
|---|---|---|
| **yolov8n, 100e, cosine LR** | 50 epochs may under-train; cosine LR + longer often adds a few mAP points for free | more compute, mild overfit |
| **yolov8n, 100e, imgsz 960** | BFMC signs are *small*; more input resolution = more pixels on target | ~2× inference latency — may break the Jetson budget |
| **yolov8s, 100e, cosine** | a bigger backbone has more capacity for 13 classes | larger engine, higher latency |
| **yolov8s, 100e, heavy aug** | mixup + copy-paste combat class imbalance (rare `roadblock`/`highway_*`) | can hurt if over-applied |
| **yolov8m, 100e** | establishes the accuracy *ceiling* — how much are we leaving on the table? | far too slow to deploy as-is |

## The real lesson, independent of the numbers

1. **Resolution probably matters more than model size here.** Small-object detection is resolution-bound;
   640 may be the true limiter, not the nano backbone. If `imgsz 960` wins big, the right production move
   is a 960 nano model (if latency allows) before a bigger backbone.
2. **The weak classes are a labelling problem, not a model problem.** No architecture fixes 200 noisy
   `roadblock` labels. More/cleaner data for the rare classes beats a bigger network.
3. **Accuracy you can’t run doesn’t count.** yolov8m may top the table and still be undeployable. The honest
   metric is *mAP achievable within the Jetson latency budget* — which is why the baseline shipped.
4. **Quantization is the free lunch we did take** (FP16) and the one to push further: INT8 with a
   calibration set could recover latency headroom to afford a higher-resolution or larger model.

## How to read the results

Once `hpc/run_cv_train.slurm` finishes, `runs/summary.json` and [05_results.md](05_results.md) hold the
head-to-head mAP. Compare each `alt_*` against `baseline_yolov8n_50e_640` on **mAP50-95** *and* note the
implied latency cost — a win that doubles inference time is only a win if quantization pays it back.

> The point of this branch is not to crown a "better" model. It is to make the trade-offs explicit, so the
> next team decides with numbers instead of habit.
