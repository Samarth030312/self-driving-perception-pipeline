#!/usr/bin/env python3
"""
export_onnx.py — YOLOv8n → ONNX Export (BFMC SAFE)
==================================================
Competition-safe export for Jetson TensorRT pipeline.

Guarantees:
- Opset 17
- Static batch=1
- Static 640x640
- Float32 graph
- Graph simplified
- ONNX validated

Team OdyssiX — BFMC 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def export_onnx(
    weights: str,
    output: str,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = True,
) -> Path:

    from ultralytics import YOLO
    import onnx

    weights_path = Path(weights)

    # -----------------------------
    # HARD SAFETY CHECKS
    # -----------------------------
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    if "yolov8n" not in weights_path.name.lower():
        print("[WARN] Weights name does not contain 'yolov8n'. Make sure this is intended.")

    print(f"[export] Loading weights: {weights_path}")

    model = YOLO(str(weights_path))

    print("[export] Export config:")
    print(f"         opset={opset}")
    print(f"         imgsz={imgsz}")
    print(f"         simplify={simplify}")
    print("         dynamic=False (FORCED)")
    print("         half=False (FORCED FLOAT32)")
    print("         batch=1 (STATIC)")

    # -----------------------------
    # EXPORT
    # -----------------------------
    raw_export = model.export(
        format="onnx",
        opset=opset,
        imgsz=imgsz,
        dynamic=False,
        simplify=simplify,
        half=False,  # ALWAYS FP32 FOR TRT BUILD STABILITY
        batch=1,
    )

    exported = Path(raw_export)
    target = Path(output)

    # Handle if ultralytics returns same path or temp path
    if exported.resolve() != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        exported.replace(target)

    print(f"[export] ONNX saved → {target}")

    # -----------------------------
    # VALIDATE ONNX
    # -----------------------------
    print("[export] Validating ONNX graph…")

    model_onnx = onnx.load(str(target))
    onnx.checker.check_model(model_onnx)

    print("[export] ONNX VALID ✓")

    # -----------------------------
    # PRINT IO SHAPES
    # -----------------------------
    print("[export] Graph IO:")
    for inp in model_onnx.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"   INPUT  {inp.name}: {shape}")

    for out in model_onnx.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"   OUTPUT {out.name}: {shape}")

    print("[export] DONE ✓")
    return target


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLOv8n → ONNX (BFMC SAFE)")

    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="models/yolov8n.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-simplify", action="store_true")

    args = parser.parse_args()

    try:
        export_onnx(
            args.weights,
            args.output,
            args.imgsz,
            args.opset,
            not args.no_simplify,
        )
        return 0

    except Exception as e:
        print(f"[export] FAILED ❌")
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
