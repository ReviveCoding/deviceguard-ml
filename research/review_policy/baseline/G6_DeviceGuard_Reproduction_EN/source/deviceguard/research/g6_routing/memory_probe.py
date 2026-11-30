"""Measure model-array residency in a fresh Linux interpreter, excluding data preparation."""

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np


def resident_kib():
    line = next(
        s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmRSS:")
    )
    return int(line.split()[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = resident_kib()
    with np.load(args.layout) as pack:
        weights = {key: pack[key] for key in pack.files}
    library = ctypes.CDLL(str(args.kernel.resolve()))
    fn = library.g6_margin
    f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [f32, ctypes.c_int, ctypes.c_int, i32, ctypes.c_int, i32, f64, i32, i32, f64]
    fn.restype = None
    output = np.empty(1, np.float64)
    for _ in range(16):
        fn(
            np.zeros(14, np.float32),
            1,
            14,
            weights["roots"],
            len(weights["roots"]),
            weights["feature"],
            weights["value"],
            weights["left"],
            weights["right"],
            output,
        )
    after = resident_kib()
    result = {
        "before_kib": baseline,
        "after_load_and_inference_kib": after,
        "increment_kib": after - baseline,
        "arrays_bytes": sum(v.nbytes for v in weights.values()),
        "export_layout_bytes": args.layout.stat().st_size,
        "scope": "fresh WSL CPU process, NumPy already imported, single serving layout",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
