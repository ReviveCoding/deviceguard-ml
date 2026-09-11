"""Frozen host-side surrogate resource benchmarks for V6 source models."""

from __future__ import annotations

import json
import os
import resource
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import xgboost as xgb

from deviceguard.v6.core import HOST_LABEL, CompactMLP, standardized


def latency(call: Callable[[], Any], calls: int = 1000, warmup: int = 100) -> dict[str, float]:
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(calls):
        started = time.perf_counter_ns()
        call()
        samples.append((time.perf_counter_ns() - started) / 1e6)
    return {
        "calls": calls,
        "p50_ms": float(np.quantile(samples, 0.50)),
        "p95_ms": float(np.quantile(samples, 0.95)),
        "p99_ms": float(np.quantile(samples, 0.99)),
    }


def load_mlp(path: Path) -> CompactMLP:
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = CompactMLP(14, tuple(bundle["metadata"]["hidden"]))
    model.load_state_dict(bundle["state_dict"])
    return model.eval()


def main() -> None:
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    root = runtime / "models/v6"
    matrix = np.load(runtime / "data/curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    indices = np.load(runtime / "data/validated/v5/role_indices.npz")["CANDIDATE_SELECTION"]
    raw = np.asarray(matrix[indices[:4096]], dtype=np.float32)
    scaler = np.load(root / "standardizer.npz")
    data = standardized(raw, scaler["mean"], scaler["std"])
    one_raw, one = raw[:1], data[:1]
    rows: list[dict[str, Any]] = []

    started = time.perf_counter()
    logistic = joblib.load(root / "logistic_regression.joblib")
    load_s = time.perf_counter() - started
    measure = latency(lambda: logistic.predict_proba(one))
    started = time.perf_counter()
    logistic.predict_proba(data)
    throughput_s = time.perf_counter() - started
    rows.append(
        {
            "model": "logistic_regression",
            "device": "CPU",
            "load_seconds": load_s,
            **measure,
            "throughput_rows_per_second": len(data) / throughput_s,
            "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
    )

    started = time.perf_counter()
    booster = xgb.Booster()
    booster.load_model(root / "xgboost_edge_cuda.ubj")
    booster.set_param({"device": "cpu"})
    load_s = time.perf_counter() - started
    measure = latency(lambda: booster.inplace_predict(one_raw))
    started = time.perf_counter()
    booster.inplace_predict(raw)
    throughput_s = time.perf_counter() - started
    rows.append(
        {
            "model": "xgboost_edge",
            "device": "CPU",
            "load_seconds": load_s,
            **measure,
            "throughput_rows_per_second": len(raw) / throughput_s,
            "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
    )

    for name in ("compact_mlp_plain", "compact_mlp_distilled"):
        started = time.perf_counter()
        model = load_mlp(root / f"{name}.pt")
        load_s = time.perf_counter() - started
        tensor_one = torch.from_numpy(one)
        tensor_batch = torch.from_numpy(data)
        with torch.inference_mode():
            measure = latency(lambda active=model, item=tensor_one: active(item))
            started = time.perf_counter()
            model(tensor_batch)
            throughput_s = time.perf_counter() - started
        rows.append(
            {
                "model": name,
                "device": "CPU",
                "load_seconds": load_s,
                **measure,
                "throughput_rows_per_second": len(data) / throughput_s,
                "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            }
        )
        cuda_model = model.cuda()
        cuda_one = tensor_one.cuda()
        cuda_batch = tensor_batch.cuda()
        torch.cuda.reset_peak_memory_stats()

        def gpu_call(active: CompactMLP = cuda_model, item: torch.Tensor = cuda_one) -> None:
            with torch.inference_mode():
                active(item)
            torch.cuda.synchronize()

        gpu_measure = latency(gpu_call)
        with torch.inference_mode():
            torch.cuda.synchronize()
            started = time.perf_counter()
            cuda_model(cuda_batch)
            torch.cuda.synchronize()
            throughput_s = time.perf_counter() - started
        rows.append(
            {
                "model": name,
                "device": "CUDA_HOST_SURROGATE",
                "load_seconds": None,
                **gpu_measure,
                "throughput_rows_per_second": len(data) / throughput_s,
                "peak_cuda_allocation_bytes": int(torch.cuda.max_memory_allocated()),
            }
        )
    output = {
        "status": "PASS",
        "label": HOST_LABEL,
        "not_apple_runtime": True,
        "not_iphone_or_mac_or_neural_engine": True,
        "cpu_warmup": 100,
        "measured_calls": 1000,
        "throughput_batch": 4096,
        "rows": rows,
    }
    destination = repo / "artifacts/v6/HOST_RESOURCE_RESULTS.json"
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
