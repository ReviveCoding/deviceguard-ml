"""Canonical locked-role readout for already-frozen federated V6 models."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from deviceguard.v6.core import CompactMLP, expected_calibration_error, predict_mlp, standardized

SEED = 20260910


def load_model(path: Path) -> CompactMLP:
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = CompactMLP(14, tuple(bundle["metadata"]["hidden"]))
    model.load_state_dict(bundle["state_dict"])
    return model


def partition(
    indices: np.ndarray, raw: np.ndarray, times: np.ndarray, design: str
) -> list[np.ndarray]:
    if design == "IID_LIKE":
        order = np.random.default_rng(SEED).permutation(indices)
    else:
        order = indices[np.lexsort((times[indices], raw[indices, 1]))]
    return [np.asarray(part, dtype=np.int64) for part in np.array_split(order, 20)]


def main() -> None:
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    source = json.loads((repo / "artifacts/v6/FEDERATED_RESULTS.json").read_text())
    raw = np.load(runtime / "data/curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    labels = np.load(runtime / "data/curated/v5/labels.npy")
    times = np.load(runtime / "data/curated/v5/transaction_dt.npy")
    locked = np.load(runtime / "data/validated/v5/role_indices.npz")["LOCKED_FUTURE_V5"]
    scaler = np.load(runtime / "models/v6/standardizer.npz")
    x = standardized(np.asarray(raw[locked], dtype=np.float32), scaler["mean"], scaler["std"])
    y = labels[locked]
    local_index = np.arange(len(locked))
    rows: list[dict[str, Any]] = []
    for run in source["runs"]:
        path = Path(run["artifact"]["path"])
        model = load_model(path)
        scores = predict_mlp(model, x)
        design = run["design"]
        client_parts = partition(local_index, np.asarray(raw[locked]), times[locked], design)
        client_ap = []
        for part in client_parts:
            if int(y[part].sum()) >= 15 and int((y[part] == 0).sum()) >= 100:
                client_ap.append(float(average_precision_score(y[part], scores[part])))
        target = 0.95 * float(average_precision_score(y, scores))
        reached = [item["round"] for item in run["history"] if item["average_precision"] >= target]
        rows.append(
            {
                "design": design,
                "noise_multiplier": run["noise_multiplier"],
                "global_average_precision": float(average_precision_score(y, scores)),
                "brier": float(np.mean((y - scores) ** 2)),
                "ece": expected_calibration_error(y, scores),
                "median_supported_client_ap": float(np.median(client_ap)) if client_ap else None,
                "worst_supported_client_ap": min(client_ap) if client_ap else None,
                "supported_client_count": len(client_ap),
                "client_ap_std": float(np.std(client_ap)) if client_ap else None,
                "rounds_to_95pct_final_development_ap": min(reached) if reached else None,
                "model_update_bytes": run["model_update_bytes"],
                "total_simulated_communication_bytes": run["total_simulated_communication_bytes"],
                "epsilon": None,
                "delta": 0.00001,
                "formal_privacy": False,
                "privacy_reason": run["privacy_accounting"]["reason"],
            }
        )
    output = {
        "status": "PASS",
        "canonical_run_id": "deviceguard-v6-canonical-20260910",
        "evidence_class": "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
        "unit": "SYNTHETIC_CLIENT_PARTITIONS",
        "rows": rows,
        "secure_aggregation": source["secure_aggregation"],
    }
    (repo / "artifacts/v6/FEDERATED_CANONICAL_RESULTS.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
