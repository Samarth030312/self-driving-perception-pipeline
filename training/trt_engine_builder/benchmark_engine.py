#!/usr/bin/env python3
"""
benchmark_engine.py — TensorRT Engine Benchmark (OdyssiX BFMC Edition)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


# -------------------------------------------------
# GPU MEMORY (JETSON + PC SAFE)
# -------------------------------------------------
def gpu_mem_mb() -> float:
    # Try Jetson tegrastats first
    try:
        out = subprocess.check_output(
            ["tegrastats", "--interval", "100", "--count", "1"],
            text=True,
        )
        # Example parse: RAM 1990/7763MB
        if "RAM" in out:
            part = out.split("RAM")[1].split("MB")[0]
            used = part.split("/")[0].strip()
            return float(used)
    except Exception:
        pass

    # Fallback → PC nvidia-smi
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,nounits,noheader"],
            text=True,
        )
        return float(out.strip().split("\n")[0])
    except Exception:
        return -1.0


# -------------------------------------------------
# ENGINE INFO PRINT
# -------------------------------------------------
def print_engine_info(engine):
    print("\n[engine] Bindings:")
    for i in range(engine.num_bindings):
        name = engine.get_binding_name(i)
        shape = engine.get_binding_shape(i)
        dtype = engine.get_binding_dtype(i)
        io = "INPUT" if engine.binding_is_input(i) else "OUTPUT"
        print(f"  {io:6s} {name:20s} {shape} {dtype}")


# -------------------------------------------------
# BENCHMARK
# -------------------------------------------------
def benchmark(engine_path: str, iters: int = 500, warmup: int = 50) -> dict:

    runtime = trt.Runtime(TRT_LOGGER)

    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    print_engine_info(engine)

    # --- Allocate buffers dynamically ---
    host_buffers = []
    bindings = []

    for i in range(engine.num_bindings):
        shape = tuple(engine.get_binding_shape(i))
        dtype = trt.nptype(engine.get_binding_dtype(i))

        if engine.binding_is_input(i):
            buf = np.random.randn(*shape).astype(dtype)
        else:
            buf = np.zeros(shape, dtype=dtype)

        host_buffers.append(buf)
        bindings.append(buf.ctypes.data)

    mem_before = gpu_mem_mb()

    # --- Warmup ---
    for _ in range(warmup):
        context.execute_v2(bindings)

    mem_after = gpu_mem_mb()

    # --- Benchmark ---
    latencies = []

    for _ in range(iters):
        t0 = time.perf_counter()
        context.execute_v2(bindings)
        latencies.append((time.perf_counter() - t0) * 1000)

    # --- Stats ---
    lat = sorted(latencies)
    n = len(lat)

    stats = {
        "avg": sum(lat) / n,
        "p50": lat[int(n * 0.50)],
        "p95": lat[int(n * 0.95)],
        "p99": lat[min(int(n * 0.99), n - 1)],
        "min": lat[0],
        "max": lat[-1],
    }

    result = {
        "engine": engine_path,
        "iterations": iters,
        "latency_ms": stats,
        "fps": 1000.0 / stats["avg"],
        "gpu_mem_mb": {
            "before": mem_before,
            "after": mem_after,
            "delta": mem_after - mem_before if mem_before > 0 else -1,
        },
    }

    return result


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--json", default=None)
    args = p.parse_args()

    r = benchmark(args.engine, args.iters, args.warmup)

    print("\n" + "=" * 55)
    print(" OdyssiX ENGINE BENCHMARK")
    print("=" * 55)

    for k, v in r["latency_ms"].items():
        print(f"{k:5s}: {v:7.2f} ms")

    print(f"FPS : {r['fps']:.2f}")

    mem = r["gpu_mem_mb"]
    print(f"GPU : {mem['before']} → {mem['after']} MB")

    p95 = r["latency_ms"]["p95"]
    print(f"\nTarget P95 < 15ms → {p95:.2f}ms → {'PASS ✓' if p95 < 15 else 'FAIL ✗'}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=2)
        print(f"Saved → {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
