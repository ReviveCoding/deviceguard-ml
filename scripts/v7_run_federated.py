#!/usr/bin/env python3
"""Run the frozen V7 Flower matrix sequentially on one local Simulation Engine."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")
REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
APP = REPO / "federated_v7/deviceguard_fl"
FLWR = RUNTIME / "envs/federated-v7/bin/flwr"
OUT = RUNTIME / "runs/v7/federated"


def output_path(mode: str, design: str, noise: float) -> Path:
    return OUT / f"{mode}__{design}__noise_{noise:g}.json"


def run_one(mode: str, design: str, noise: float) -> None:
    target = output_path(mode, design, noise)
    if target.exists():
        print(f"SKIP {target.name}", flush=True)
        return
    config = f'mode="{mode}" design="{design}" noise-multiplier={noise}'
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PATH"] = f"{FLWR.parent}:/usr/local/bin:/usr/bin:/bin"
    print(f"RUN {mode} {design} noise={noise:g}", flush=True)
    completed = subprocess.run(
        [str(FLWR), "run", str(APP), "--run-config", config, "--stream"],
        env=env,
        check=False,
        timeout=600,
    )
    if completed.returncode != 0 or not target.exists():
        raise RuntimeError(
            f"Flower run failed: mode={mode}, design={design}, "
            f"noise={noise:g}, exit={completed.returncode}, output={target.exists()}"
        )


def main() -> None:
    for design in ("IID_LIKE", "NON_IID_TEMPORAL_CATEGORY"):
        run_one("baseline", design, 2.0)
        for noise in (1.0, 2.0, 4.0, 8.0):
            run_one("dp", design, noise)
        run_one("secagg", design, 2.0)
        run_one("dp_secagg", design, 2.0)
    print("PASS_FROZEN_FLOWER_MATRIX", flush=True)


if __name__ == "__main__":
    main()
