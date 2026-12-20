#!/usr/bin/env python3
"""
export_deployment_model.py — OdyssiX Deployment Export Pipeline
PC:  .pt → ONNX
Jetson: ONNX → TRT → Runtime

BFMC SAFE VERSION
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


# -------------------------------------------------
# STEP RUNNER
# -------------------------------------------------
def run_step(name: str, cmd: list[str]) -> bool:
    print(f"\n{'─'*55}")
    print(f"STEP → {name}")
    print(f"{'─'*55}")
    print("CMD:", " ".join(cmd))

    result = subprocess.run(cmd)
    ok = result.returncode == 0

    print(f"RESULT → {'PASS ✓' if ok else 'FAIL ✗'}")
    return ok


# -------------------------------------------------
# MAIN EXPORT PIPELINE
# -------------------------------------------------
def export_pipeline(
    weights: str,
    output: str,
    imgsz: int = 640,
    classes: int | None = None,
    build_trt_local: bool = False,
    jetson_ip: str | None = None,
    jetson_models_path: str | None = None,
) -> dict:

    weights = Path(weights).expanduser()
    out = Path(output).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    onnx_path = out / f"bfmc_{ts}.onnx"
    engine_path = out / f"bfmc_fp16_{ts}.engine"

    # -------------------------------------------------
    # TOOL PATH RESOLUTION (SAFE)
    # -------------------------------------------------
    tools_root = Path.home() / "tools"
    trt_tools = tools_root / "trt_engine_builder"

    export_script = trt_tools / "export_onnx.py"
    build_script = trt_tools / "build_engine_fp16.py"
    inspect_script = trt_tools / "inspect_engine_bindings.py"

    report = {
        "timestamp": ts,
        "weights": str(weights),
        "steps": {},
    }

    # -------------------------------------------------
    # STEP 1 → ONNX EXPORT (PC ALWAYS)
    # -------------------------------------------------
    ok = run_step(
        "Export ONNX",
        [
            sys.executable,
            str(export_script),
            "--weights", str(weights),
            "--output", str(onnx_path),
            "--imgsz", str(imgsz),
        ],
    )

    report["steps"]["onnx_export"] = "PASS" if ok else "FAIL"

    if not ok:
        report["status"] = "FAILED"
        return report

    # -------------------------------------------------
    # STEP 2 → OPTIONAL LOCAL TRT BUILD (NOT RECOMMENDED)
    # -------------------------------------------------
    if build_trt_local:
        print("\n[WARN] Building TRT locally — ONLY OK if GPU matches Jetson")

        ok = run_step(
            "Local TRT Build",
            [
                sys.executable,
                str(build_script),
                "--onnx", str(onnx_path),
                "--output", str(engine_path),
            ],
        )

        report["steps"]["trt_build_local"] = "PASS" if ok else "FAIL"

        if ok and classes:
            verify_ok = run_step(
                "Inspect Engine",
                [
                    sys.executable,
                    str(inspect_script),
                    "--engine", str(engine_path),
                    "--classes", str(classes),
                ],
            )
            report["steps"]["verify"] = "PASS" if verify_ok else "FAIL"

    # -------------------------------------------------
    # STEP 3 → DEPLOY ONNX TO JETSON (SAFE PATH)
    # -------------------------------------------------
    if jetson_ip and jetson_models_path:
        print("\n[INFO] Deploying ONNX to Jetson for TRT build there")

        ok = run_step(
            "SCP ONNX → Jetson",
            [
                "scp",
                str(onnx_path),
                f"{jetson_ip}:{jetson_models_path}/bfmc.onnx",
            ],
        )

        report["steps"]["scp_onnx_to_jetson"] = "PASS" if ok else "FAIL"

    report["status"] = "SUCCESS"
    report["onnx"] = str(onnx_path)
    report["engine"] = str(engine_path) if engine_path.exists() else None

    report_file = out / f"deploy_report_{ts}.json"
    report_file.write_text(json.dumps(report, indent=2))

    print("\n" + "="*60)
    print("DEPLOYMENT SUMMARY")
    print("="*60)

    for step, status in report["steps"].items():
        icon = "✓" if status == "PASS" else "✗"
        print(f"{icon} {step}: {status}")

    print("="*60)

    return report


# -------------------------------------------------
# CLI
# -------------------------------------------------
def main() -> int:

    p = argparse.ArgumentParser()

    p.add_argument("--weights", required=True)
    p.add_argument("--output", default="~/models/deploy")
    p.add_argument("--imgsz", type=int, default=640)

    p.add_argument("--classes", type=int, default=None)

    p.add_argument("--build-trt-local", action="store_true")

    p.add_argument("--jetson-ip", default=None)
    p.add_argument("--jetson-models-path", default="/home/odyssix/models")

    args = p.parse_args()

    result = export_pipeline(
        weights=args.weights,
        output=args.output,
        imgsz=args.imgsz,
        classes=args.classes,
        build_trt_local=args.build_trt_local,
        jetson_ip=args.jetson_ip,
        jetson_models_path=args.jetson_models_path,
    )

    return 0 if result.get("status") == "SUCCESS" else 1


if __name__ == "__main__":
    sys.exit(main())
