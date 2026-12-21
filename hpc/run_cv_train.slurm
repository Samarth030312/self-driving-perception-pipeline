#!/bin/bash
#SBATCH -J rr_cv
#SBATCH -p gpu
#SBATCH --gres=gpu:H100:1
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o rr_cv_%j.out
#SBATCH -e rr_cv_%j.err
# YOLOv8 BFMC perception: reproduce the as-done baseline + a hyperparameter sweep.
# Runs inside the persistent Apptainer container (no per-job dependency installs).
set -u
module load apptainer 2>/dev/null
SIF="$HOME/containers/ultralytics.sif"
CV="$HOME/roboracer/cv"
W="$CV/weights"
RUNS="$CV/runs"
mkdir -p "$RUNS"

# --- data yaml with HPC-absolute paths ---
DATA="$CV/bfmc_hpc.yaml"
cat > "$DATA" <<YAML
path: $CV/dataset/yolo_dataset
train: images/train
val: images/val
test: images/test
nc: 13
names: [car, crosswalk, highway_entry, highway_exit, no_entry, onewayroad, parking, pedestrian, priority, roadblock, roundabout, stop, trafficlight]
YAML

# --- pre-flight: fail fast with a clear message if any input is missing, so a
#     bad path / missing file can never burn ~days of queue + GPU time silently. ---
DS="$CV/dataset/yolo_dataset"
pf=0
[ -f "$SIF" ] || { echo "PREFLIGHT FAIL: container missing: $SIF"; pf=1; }
for m in yolov8n.pt yolov8s.pt yolov8m.pt; do
  [ -f "$W/$m" ] || { echo "PREFLIGHT FAIL: base weight missing: $W/$m"; pf=1; }
done
for d in images/train images/val labels/train labels/val; do
  [ -d "$DS/$d" ] || { echo "PREFLIGHT FAIL: dataset dir missing: $DS/$d"; pf=1; }
done
[ -s "$DATA" ] || { echo "PREFLIGHT FAIL: data yaml not written: $DATA"; pf=1; }
[ "$pf" -eq 0 ] || { echo "Aborting before GPU work -- fix inputs and resubmit."; exit 2; }
echo "PREFLIGHT OK: container, weights, dataset splits, and $DATA all present."

run () {  # name  model  epochs  imgsz  batch  extra...
  local name="$1" model="$2" epochs="$3" imgsz="$4" batch="$5"; shift 5
  echo "=== TRAIN $name ($(date)) ==="
  apptainer exec --nv "$SIF" yolo detect train \
      model="$W/$model" data="$DATA" epochs="$epochs" imgsz="$imgsz" batch="$batch" \
      project="$RUNS" name="$name" exist_ok=True seed=0 deterministic=True verbose=False \
      "$@" > "$RUNS/log_$name.txt" 2>&1 \
    && echo "DONE $name" || echo "FAIL $name"
}

apptainer exec --nv "$SIF" python3 -c "import torch;print('cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" || true

# ---- BRANCH 1: as-done baseline (yolov8n, 50e, 640, default aug) ----
run baseline_yolov8n_50e_640 yolov8n.pt 50 640 64

# ---- BRANCH 2: "what we'd do differently" sweep ----
run alt_yolov8n_100e_640_coslr yolov8n.pt 100 640 64 cos_lr=True close_mosaic=15
run alt_yolov8n_100e_960_hires yolov8n.pt 100 960 32 cos_lr=True
run alt_yolov8s_100e_640_coslr yolov8s.pt 100 640 48 cos_lr=True close_mosaic=15
run alt_yolov8s_100e_640_heavyaug yolov8s.pt 100 640 48 cos_lr=True mixup=0.1 copy_paste=0.1 close_mosaic=15
run alt_yolov8m_100e_640 yolov8m.pt 100 640 32 cos_lr=True

# ---- collate best metrics per run ----
apptainer exec "$SIF" python3 - "$RUNS" <<'PY'
import csv, json, sys, os, glob
runs = sys.argv[1]
out = {}
for d in sorted(glob.glob(os.path.join(runs, "*/"))):
    csvp = os.path.join(d, "results.csv")
    if not os.path.isfile(csvp): continue
    rows = list(csv.DictReader(open(csvp)))
    if not rows: continue
    k = lambda r,key: float(r.get(key, r.get(key.strip(), 0)) or 0)
    best = max(rows, key=lambda r: k(r, "metrics/mAP50-95(B)"))
    out[os.path.basename(d.rstrip("/"))] = {
        "epochs_run": len(rows),
        "mAP50": round(k(best, "metrics/mAP50(B)"), 4),
        "mAP50_95": round(k(best, "metrics/mAP50-95(B)"), 4),
        "precision": round(k(best, "metrics/precision(B)"), 4),
        "recall": round(k(best, "metrics/recall(B)"), 4),
    }
json.dump(out, open(os.path.join(runs, "summary.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
PY
echo "CV_TRAIN_ALL_DONE $(date)"
