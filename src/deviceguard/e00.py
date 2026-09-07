"""Empirical hardware and software qualification."""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import catboost
import coremltools
import duckdb
import numpy
import pandas
import polars
import pyarrow
import ray
import sklearn
import torch
import xgboost
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from .config import Paths
from .governance import utc_now, write_json


def _command(args: list[str]) -> dict[str, Any]:
    result = subprocess.run(args, check=False, capture_output=True, text=True)
    return {
        "command": args,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def qualify(paths: Paths) -> dict[str, Any]:
    import numpy as np

    paths.ensure()
    inventory = _command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    x = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
    y = np.asarray([0, 1, 0, 1], dtype=np.int8)
    smoke: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        model = XGBClassifier(
            n_estimators=4,
            max_depth=2,
            tree_method="hist",
            device="cuda",
            eval_metric="logloss",
        ).fit(x, y)
        smoke["xgboost_cuda"] = {
            "status": "PASS",
            "seconds": time.perf_counter() - started,
            "device_parameter": model.get_params()["device"],
            "prediction": model.predict_proba(x)[:, 1].tolist(),
        }
    except Exception as error:  # pragma: no cover - hardware dependent
        smoke["xgboost_cuda"] = {"status": "FAIL", "error": repr(error)}

    started = time.perf_counter()
    try:
        cat = CatBoostClassifier(
            iterations=3,
            depth=2,
            task_type="GPU",
            devices="0",
            verbose=False,
            allow_writing_files=False,
        ).fit(x, y)
        smoke["catboost_gpu"] = {
            "status": "PASS",
            "seconds": time.perf_counter() - started,
            "prediction": cat.predict_proba(x)[:, 1].tolist(),
        }
    except Exception as error:  # pragma: no cover - hardware dependent
        smoke["catboost_gpu"] = {"status": "FAIL", "error": repr(error)}

    started = time.perf_counter()
    try:
        tensor = torch.randn(1024, 1024, device="cuda")
        value = (tensor @ tensor).mean()
        torch.cuda.synchronize()
        smoke["pytorch_cuda"] = {
            "status": "PASS",
            "seconds": time.perf_counter() - started,
            "device": str(tensor.device),
            "value": float(value),
        }
    except Exception as error:  # pragma: no cover - hardware dependent
        smoke["pytorch_cuda"] = {"status": "FAIL", "error": repr(error)}

    try:
        ray_resources = ray.cluster_resources() if ray.is_initialized() else {"GPU": 0}
    except Exception as error:
        ray_resources = {"error": repr(error)}

    try:
        with urllib.request.urlopen("https://github.com", timeout=15) as response:
            network = {"status": "PASS", "http_status": response.status}
    except Exception as error:
        network = {"status": "FAIL", "error": repr(error)}

    with tempfile.NamedTemporaryFile(dir=paths.runtime, delete=True) as handle:
        handle.write(b"deviceguard-runtime-write-test")
        handle.flush()
        runtime_writable = Path(handle.name).exists()

    result = {
        "experiment_id": "E00",
        "measured_at": utc_now(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "kernel": platform.release(),
        "python": sys.version,
        "logical_cpus": os.cpu_count(),
        "memory": _command(["free", "-b"]),
        "disk": _command(["df", "-B1", str(paths.runtime), str(paths.repo)]),
        "nvidia_smi": inventory,
        "torch": {
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "bf16_supported": torch.cuda.is_bf16_supported()
            if torch.cuda.is_available()
            else False,
        },
        "versions": {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "polars": polars.__version__,
            "pyarrow": pyarrow.__version__,
            "duckdb": duckdb.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "catboost": catboost.__version__,
            "ray": ray.__version__,
            "coremltools": coremltools.__version__,
        },
        "smoke": smoke,
        "ray_resources_before_init": ray_resources,
        "runtime_root": str(paths.runtime),
        "runtime_writable": runtime_writable,
        "network": network,
        "tools": {name: shutil.which(name) for name in ["uv", "git", "java", "pandoc", "pdflatex"]},
        "resource_policy": {"max_heavy_gpu_jobs": 1, "memory_heavy_cpu_workers": 4},
    }
    write_json(paths.repo / "artifacts" / "e00_environment.json", result)
    return result


def print_qualification(paths: Paths) -> None:
    print(json.dumps(qualify(paths), indent=2, default=str))
