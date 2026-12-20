# 05 — Results

> **Status: training in progress on the HPC H100.** This page is auto-filled from `runs/summary.json`
> when `hpc/run_cv_train.slurm` completes — baseline reproduction + the `alternatives` sweep, head to head.

Planned table (mAP is mean average precision; higher is better):

| run | model | epochs | imgsz | mAP50 | mAP50-95 | precision | recall |
|---|---|---|---|---|---|---|---|
| baseline_yolov8n_50e_640 | n | 50 | 640 | _pending_ | _pending_ | _pending_ | _pending_ |
| alt_yolov8n_100e_640_coslr | n | 100 | 640 | _pending_ | _pending_ | — | — |
| alt_yolov8n_100e_960_hires | n | 100 | 960 | _pending_ | _pending_ | — | — |
| alt_yolov8s_100e_640_coslr | s | 100 | 640 | _pending_ | _pending_ | — | — |
| alt_yolov8s_100e_640_heavyaug | s | 100 | 640 | _pending_ | _pending_ | — | — |
| alt_yolov8m_100e_640 | m | 100 | 640 | _pending_ | _pending_ | — | — |

Interpretation guidance is in [06_what_wed_do_differently.md](06_what_wed_do_differently.md): read each
`alt_*` against the baseline on **mAP50-95**, and weigh every gain against its latency cost on the Jetson.
