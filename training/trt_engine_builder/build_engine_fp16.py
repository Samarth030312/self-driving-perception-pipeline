#!/usr/bin/env python3
"""
build_engine_fp16.py — ONNX → TensorRT FP16 Engine
=====================================================
Builds optimized engine. Run on TARGET Jetson (engines are GPU-arch specific).

Usage:
    python3 build_engine_fp16.py --onnx yolov8n.onnx --output yolov8n_fp16.engine

Team OdyssiX — BFMC 2026
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def build_engine(onnx_path: str, output_path: str, fp16: bool = True, workspace_gb: float = 1.0) -> Path:
    """Build TRT engine from ONNX. FP16, single optimization profile, static shapes."""
    onnx_file = Path(onnx_path)
    if not onnx_file.exists():
        raise FileNotFoundError(f"ONNX not found: {onnx_file}")

    print(f"[build] ONNX={onnx_file} FP16={fp16} workspace={workspace_gb}GB")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_file, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  Parse error: {parser.get_error(i)}")
            raise RuntimeError("ONNX parse failed")

    # Log I/O
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f"[build]   Input:  {inp.name} {inp.shape}")
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f"[build]   Output: {out.name} {out.shape}")

    # Config
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("[build] FP16 enabled ✓")

    # Single optimization profile (static shapes)
    profile = builder.create_optimization_profile()
    inp = network.get_input(0)
    shape = tuple(inp.shape)
    profile.set_shape(inp.name, shape, shape, shape)
    config.add_optimization_profile(profile)

    # Build
    print("[build] Building engine (may take several minutes)...")
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine build failed")
    build_s = time.time() - t0

    out = Path(output_path)
    with open(out, "wb") as f:
        f.write(serialized)

    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"[build] Done in {build_s:.1f}s — {out} ({size_mb:.1f} MB)")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Build TRT FP16 engine")
    p.add_argument("--onnx", required=True)
    p.add_argument("--output", default="yolov8n_fp16.engine")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--workspace", type=float, default=1.0)
    args = p.parse_args()
    try:
        build_engine(args.onnx, args.output, not args.no_fp16, args.workspace)
        return 0
    except Exception as e:
        print(f"[build] FAILED: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
