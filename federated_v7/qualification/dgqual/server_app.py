"""Synthetic-vector SecAgg+ qualification server."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from flwr.common import Context, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import Grid, LegacyContext, ServerApp, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow

OUTPUT = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime/runs/v7/secagg_qualification.json")


class EvidenceFedAvg(FedAvg):
    def aggregate_fit(self, server_round: int, results: Any, failures: Any):  # type: ignore[no-untyped-def]
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is not None:
            parameters, metrics = aggregated
            vector = parameters_to_ndarrays(parameters)[0]
            error = float(np.max(np.abs(vector - np.asarray([3.0, 6.0]))))
            payload = {
                "status": (
                    "PASS_SECAGGPLUS_AGGREGATE_COMPLETED"
                    if error <= 1e-4
                    else "FAIL_SECAGGPLUS_AGGREGATE_MISMATCH"
                ),
                "round": server_round,
                "aggregate": vector.tolist(),
                "expected": [3.0, 6.0],
                "max_abs_error": error,
                "results_received_after_unmask": len(results),
                "failures": len(failures),
                "metrics": metrics,
            }
            payload["aggregate_sha256"] = hashlib.sha256(vector.tobytes()).hexdigest()
            OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return aggregated


app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    strategy = EvidenceFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=5,
        min_available_clients=5,
        initial_parameters=ndarrays_to_parameters([np.zeros(2, dtype=np.float64)]),
    )
    legacy = LegacyContext(
        context=context,
        config=ServerConfig(num_rounds=int(context.run_config["num-server-rounds"])),
        strategy=strategy,
    )
    workflow = DefaultWorkflow(
        fit_workflow=SecAggPlusWorkflow(
            num_shares=int(context.run_config["num-shares"]),
            reconstruction_threshold=int(context.run_config["reconstruction-threshold"]),
            max_weight=1.0,
            clipping_range=16.0,
        )
    )
    workflow(grid, legacy)
