# 04 — Training on the HPC cluster (the reproducible way)

Training on a laptop is slow and non-reproducible. We run it on an HPC cluster with **H100** GPUs, inside a
**persistent container** so no job ever reinstalls dependencies.

## Why a persistent container (and why Apptainer, not Docker)

Shared HPC clusters don’t give users Docker (it needs root). The standard is **Apptainer** (formerly
Singularity), which runs unprivileged from a single `.sif` image file. We build it **once**:

```bash
module load apptainer
apptainer pull ~/containers/ultralytics.sif docker://ultralytics/ultralytics:latest
```

That `.sif` carries CUDA + PyTorch + ultralytics + OpenCV. Every training job then does
`apptainer exec --nv ultralytics.sif yolo ...` — the `--nv` flag exposes the GPUs. No pip, no conda, no
per-job setup, identical environment every time. Reuse it forever; rebuild only to upgrade.

## One-time data staging

```bash
rsync -a datasets/yolo_dataset/ <cluster>:~/roboracer/cv/dataset/yolo_dataset/
```

The Slurm script writes a `bfmc_hpc.yaml` with cluster-absolute paths at run time, so the dataset’s own
`data.yaml` (which has workstation paths) is never used on the cluster.

## Submit

```bash
sbatch hpc/run_cv_train.slurm
```

The job ([`run_cv_train.slurm`](../hpc/run_cv_train.slurm)) runs **six trainings back-to-back** inside the
container on one H100, then writes `runs/summary.json` with best mAP per run:

| run | purpose |
|---|---|
| `baseline_yolov8n_50e_640` | reproduce exactly what shipped (branch `main`) |
| `alt_yolov8n_100e_640_coslr` | longer + cosine LR |
| `alt_yolov8n_100e_960_hires` | higher input resolution for small signs |
| `alt_yolov8s_100e_640_coslr` | bigger backbone (small) |
| `alt_yolov8s_100e_640_heavyaug` | small + mixup/copy-paste |
| `alt_yolov8m_100e_640` | medium backbone (capacity ceiling) |

## Scheduling reality

The `gpu` partition is shared and can be deep — plan for queue time, not instant start. One consolidated
job (six trainings inside it) is used instead of six separate jobs or a job array, because the cluster’s
QoS caps concurrent GPU jobs per user. Shorter walltime requests back-fill into scheduling gaps sooner, so
the `-t` is kept tight. Results land in [`docs/05_results.md`](05_results.md) once the job completes.

## Pre-flight checks (so a run never fails silently)

A GPU job can wait **days** in the queue before it starts, which makes a trivial missing-file mistake
expensive — you only find out *after* the wait. The Slurm script therefore validates every input **before**
it touches the GPU and aborts in seconds (`exit 2`) with a specific message if anything is missing: the
container, the three base weights, the four dataset splits, and the generated data yaml. A clean start now
prints `PREFLIGHT OK: ...`.

Two portability pitfalls it guards against, both easy to hit:

- **Dataset config paths are not portable.** A YOLO `data.yaml` hard-codes an absolute `path:` to wherever
  the dataset was built (here `/home/odyssix/datasets/yolo_dataset`, the workstation). That path does not
  exist on the cluster, so reusing it verbatim fails. The job sidesteps this by **generating**
  `bfmc_hpc.yaml` at run time with the cluster-absolute `path:` plus the 13 class names — never point the
  cluster at the workstation's yaml. (The file is created at run time, so it is absent until the job runs —
  that is expected, not an error.)
- **Compute nodes are offline.** Ultralytics will auto-download `yolov8{n,s,m}.pt` on a networked laptop,
  but cluster compute nodes usually have no outbound internet, so that download hangs or fails. The base
  weights are pre-staged into `weights/` once from the login node; the pre-flight refuses to start if any
  is absent.

## Note for GPU work on this cluster

CUDA reasoning here follows the team’s **“CUDA from First Principles”** baseline — the same first-principles
lens used for the hand-written preprocessing kernel in [03](03_tensorrt_deployment.md): know where the time
goes (memory movement vs compute), size the workspace, and prefer fused kernels over chained library calls.
