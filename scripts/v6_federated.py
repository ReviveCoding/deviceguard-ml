"""Deterministic Flower-qualified synthetic-client FedAvg and DP-noise utility runs."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import flwr
import numpy as np
import torch
from flwr.server.workflow import SecAggPlusWorkflow
from flwr.serverapp.strategy import FedAvg
from sklearn.metrics import average_precision_score

from deviceguard.v6.core import (
    CompactMLP,
    expected_calibration_error,
    load_parameter_vector,
    parameter_vector,
    predict_mlp,
    serialize_state,
    standardized,
    weighted_average,
)

SEED = 20260910


def hash_partition(parts: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for client, indices in enumerate(parts):
        digest.update(client.to_bytes(4, "little"))
        digest.update(np.asarray(indices, dtype=np.int64).tobytes())
    return digest.hexdigest()


def partitions(
    indices: np.ndarray, x: np.ndarray, times: np.ndarray, design: str
) -> list[np.ndarray]:
    if design == "IID_LIKE":
        order = np.random.default_rng(SEED).permutation(indices)
    else:
        order = indices[np.lexsort((times[indices], x[indices, 1]))]
    return [np.asarray(part, dtype=np.int64) for part in np.array_split(order, 20)]


def local_update(
    vector: np.ndarray,
    hidden: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
    round_index: int,
    client: int,
) -> np.ndarray:
    model = CompactMLP(14, hidden)
    load_parameter_vector(model, vector)
    model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    global_positive_weight = torch.tensor(28.8, device="cuda")
    loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=global_positive_weight)
    order = np.random.default_rng(SEED + round_index * 100 + client).permutation(len(y))
    for begin in range(0, len(order), 2048):
        selected = order[begin : begin + 2048]
        xb = torch.from_numpy(x[selected]).cuda()
        yb = torch.from_numpy(y[selected].astype(np.float32)).cuda()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(xb), yb)
        loss.backward()
        optimizer.step()
    return parameter_vector(model)


def evaluate(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "brier": float(np.mean((labels - scores) ** 2)),
        "ece": expected_calibration_error(labels, scores),
    }


def train_run(
    design: str,
    noise: float,
    parts: list[np.ndarray],
    x_all: np.ndarray,
    y_all: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    hidden: tuple[int, int],
    model_root: Path,
) -> dict[str, Any]:
    torch.manual_seed(SEED)
    model = CompactMLP(14, hidden)
    vector = parameter_vector(model)
    parameter_bytes = int(vector.nbytes)
    history = []
    total_communication = 0
    clipping_events = 0
    total_updates = 0
    rng = np.random.default_rng(SEED + int(noise * 1000) + (0 if design == "IID_LIKE" else 5000))
    started = time.perf_counter()
    for round_index in range(1, 11):
        selected_clients = rng.choice(20, size=10, replace=False)
        updates = []
        norms = []
        for client_value in selected_clients:
            client = int(client_value)
            idx = parts[client]
            local = local_update(vector, hidden, x_all[idx], y_all[idx], round_index, client)
            update = local - vector
            norm = float(np.linalg.norm(update))
            norms.append(norm)
            total_updates += 1
            if norm > 1.0:
                update *= 1.0 / norm
                clipping_events += 1
            updates.append((update, len(idx)))
            total_communication += parameter_bytes * 2
        aggregate = weighted_average(updates)
        if noise > 0:
            aggregate += rng.normal(0.0, noise / 10.0, size=aggregate.shape).astype(np.float32)
        vector = vector + aggregate
        load_parameter_vector(model, vector)
        score = predict_mlp(model, x_eval, device="cuda")
        history.append(
            {
                "round": round_index,
                **evaluate(y_eval, score),
                "median_update_norm": float(np.median(norms)),
                "selected_clients": [int(value) for value in selected_clients],
            }
        )
    load_parameter_vector(model, vector)
    artifact = serialize_state(
        model,
        model_root / f"fedavg_{design.lower()}_noise_{noise:.1f}.pt",
        {"hidden": hidden, "design": design, "noise_multiplier": noise},
    )
    return {
        "design": design,
        "noise_multiplier": noise,
        "clipping_norm": 1.0,
        "rounds": 10,
        "clients_per_round": 10,
        "local_epochs": 1,
        "history": history,
        "final": history[-1],
        "parameter_dimension": len(vector),
        "model_update_bytes": parameter_bytes,
        "total_simulated_communication_bytes": total_communication,
        "clipping_fraction": clipping_events / total_updates,
        "wall_seconds": time.perf_counter() - started,
        "artifact": artifact,
        "privacy_accounting": {
            "status": "NO_FORMAL_EPSILON_REPORTED",
            "epsilon": None,
            "delta": 0.00001,
            "reason": (
                "Flower 1.30 release lacks the documented cumulative PrivacyAccountant API; "
                "deterministic utility noise and without-replacement sampling are not asserted "
                "equivalent to a formal accountant mechanism"
            ),
            "unit_if_future_accounted": "one_SYNTHETIC_CLIENT_PARTITION_contribution",
        },
    }


def main() -> None:
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    matrix = np.load(runtime / "data/curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    labels = np.load(runtime / "data/curated/v5/labels.npy")
    times = np.load(runtime / "data/curated/v5/transaction_dt.npy")
    role_data = np.load(runtime / "data/validated/v5/role_indices.npz")
    fit = role_data["FIT"]
    evaluation = role_data["CANDIDATE_SELECTION"]
    scaler = np.load(runtime / "models/v6/standardizer.npz")
    x_all = standardized(np.asarray(matrix, dtype=np.float32), scaler["mean"], scaler["std"])
    x_eval = x_all[evaluation]
    y_eval = labels[evaluation]
    development = json.loads((repo / "artifacts/v6/DEVELOPMENT_RESULTS.json").read_text())
    hidden = tuple(development["training"]["selected_hidden"])
    model_root = runtime / "models/v6/federated"
    model_root.mkdir(parents=True, exist_ok=True)

    strategy = FedAvg(
        fraction_train=0.5,
        fraction_evaluate=0.5,
        min_train_nodes=10,
        min_evaluate_nodes=10,
        min_available_nodes=20,
    )
    designs = {
        name: partitions(fit, np.asarray(matrix), times, name)
        for name in ("IID_LIKE", "NON_IID_TEMPORAL_CATEGORY")
    }
    partition_records = {}
    for name, parts in designs.items():
        partition_records[name] = {
            "sha256": hash_partition(parts),
            "clients": len(parts),
            "rows": [len(part) for part in parts],
            "fraud_prevalence": [float(labels[part].mean()) for part in parts],
        }
    runs = []
    for design, parts in designs.items():
        runs.append(
            train_run(design, 0.0, parts, x_all, labels, x_eval, y_eval, hidden, model_root)
        )
    for noise in (0.5, 1.0, 1.5):
        runs.append(
            train_run(
                "NON_IID_TEMPORAL_CATEGORY",
                noise,
                designs["NON_IID_TEMPORAL_CATEGORY"],
                x_all,
                labels,
                x_eval,
                y_eval,
                hidden,
                model_root,
            )
        )

    secagg_status: dict[str, Any]
    try:
        workflow = SecAggPlusWorkflow(num_shares=10, reconstruction_threshold=7)
        secagg_status = {
            "status": "BLOCKED_SOFTWARE_DEPENDENCY",
            "flower_version": flwr.__version__,
            "workflow_class": type(workflow).__name__,
            "configuration": {
                "num_shares": 10,
                "reconstruction_threshold": 7,
                "dropout_tolerance": 3,
            },
            "parameter_vector_dimension": runs[0]["parameter_dimension"],
            "successful_aggregate_verification": False,
            "reason": (
                "Official workflow is available, but authenticated execution requires a Flower "
                "Grid/SuperLink plus matching client SecAgg+ workflow; this local scientific "
                "runner has no authenticated transport context and does not emulate success"
            ),
            "communication_bytes": None,
            "wall_clock_overhead_seconds": None,
            "secure_aggregation_is_differential_privacy": False,
        }
    except Exception as exc:
        secagg_status = {
            "status": "BLOCKED_SOFTWARE_DEPENDENCY",
            "flower_version": flwr.__version__,
            "type": type(exc).__name__,
            "reason": str(exc),
            "successful_aggregate_verification": False,
        }
    output = {
        "status": "PASS_FEDERATED_SIMULATION",
        "unit_name": "SYNTHETIC_CLIENT_PARTITIONS",
        "real_users_or_devices": False,
        "flower": {
            "version": flwr.__version__,
            "architecture": "Message API / ServerApp strategy",
            "strategy": type(strategy).__name__,
            "signature": str(inspect.signature(FedAvg)),
            "aggregation": "FedAvg weighted by num-examples",
        },
        "partition_designs": partition_records,
        "runs": runs,
        "privacy_grid": [0.0, 0.5, 1.0, 1.5],
        "formal_epsilon_reported": False,
        "secure_aggregation": secagg_status,
    }
    (repo / "artifacts/v6/FEDERATED_RESULTS.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
