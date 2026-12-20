#!/usr/bin/env python3
"""
inspect_engine_bindings.py — TRT Engine Binding Inspector (OdyssiX BFMC Edition)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


# -------------------------------------------------
# ENGINE INSPECT
# -------------------------------------------------
def inspect(engine_path: str, num_classes: int | None = None) -> None:

    path = Path(engine_path)

    if not path.exists():
        print(f"[inspect] Engine not found: {path}")
        return

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"\n[inspect] Engine: {path}")
    print(f"[inspect] Size  : {size_mb:.1f} MB")

    runtime = trt.Runtime(TRT_LOGGER)

    with open(path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    if engine is None:
        print("[inspect] ❌ Engine deserialization failed")
        return

    # -------------------------------------------------
    # ENGINE META
    # -------------------------------------------------
    print(f"[inspect] Bindings : {engine.num_bindings}")
    print(f"[inspect] Profiles : {engine.num_optimization_profiles}")

    if engine.has_implicit_batch_dimension:
        print("[inspect] Mode     : Implicit Batch")
    else:
        print("[inspect] Mode     : Explicit Batch ✓")

    if engine.fp16_mode:
        print("[inspect] Precision: FP16 ✓")
    else:
        print("[inspect] Precision: FP32")

    # -------------------------------------------------
    # BINDING TABLE
    # -------------------------------------------------
    total_bytes = 0

    print("\n" + "=" * 85)
    print(f"{'Idx':<4} {'Dir':<7} {'Name':<25} {'Shape':<20} {'Dtype':<10} {'Bytes':>12}")
    print("-" * 85)

    input_shape_ok = False

    for i in range(engine.num_bindings):

        name = engine.get_binding_name(i)
        shape = tuple(engine.get_binding_shape(i))
        dtype = engine.get_binding_dtype(i)
        is_input = engine.binding_is_input(i)

        np_dtype = np.dtype(trt.nptype(dtype))
        nbytes = int(np.prod(shape)) * np_dtype.itemsize
        total_bytes += nbytes

        direction = "INPUT" if is_input else "OUTPUT"

        print(f"{i:<4} {direction:<7} {name:<25} {str(shape):<20} {str(dtype):<10} {nbytes:>12,}")

        # -------------------------------------------------
        # BFMC SANITY CHECKS
        # -------------------------------------------------
        if is_input:
            if len(shape) == 4 and shape[1] == 3:
                input_shape_ok = True
            else:
                print(f"  ⚠ Unexpected input shape (expected NCHW RGB): {shape}")

        else:
            # Soft YOLO sanity check
            if num_classes is not None:
                last_dim = shape[-1]

                if last_dim < num_classes:
                    print(f"  ⚠ Output last dim {last_dim} < num_classes {num_classes}")

    print("-" * 85)
    print(f"Total binding memory: {total_bytes:,} bytes ({total_bytes/1024/1024:.2f} MB)")

    if not input_shape_ok:
        print("\n⚠ WARNING: Input does not look like standard RGB model input")

    print("\n[inspect] Completed ✓")


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main() -> int:

    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True)
    p.add_argument(
        "--classes",
        type=int,
        default=None,
        help="Optional class count sanity check (BFMC phase dependent)",
    )

    args = p.parse_args()

    inspect(args.engine, args.classes)

    return 0


if __name__ == "__main__":
    sys.exit(main())
