"""Matched DeviceGuard Flower baseline, DP, SecAgg+, and joint server."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from flwr.common import Context, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import Grid, LegacyContext, ServerApp, ServerConfig
from flwr.server.strategy import DifferentialPrivacyClientSideFixedClipping, FedAvg
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow
from flwr.serverapp import (
    GaussianPrivacyEvent,
    NeighboringRelation,
    PrivacyConfig,
    RdpAccountant,
    SamplingMethod,
)
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from dgfl.data import client_data, evaluation_data

RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")


def ece(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    ids = np.minimum((scores * bins).astype(int), bins - 1)
    return float(
        sum(
            float((ids == i).mean())
            * abs(float(labels[ids == i].mean()) - float(scores[ids == i].mean()))
            for i in range(bins)
            if (ids == i).any()
        )
    )


class EvidenceFedAvg(FedAvg):
    def __init__(self, *, mode: str, design: str, rounds: int, noise: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.mode = mode
        self.design = design
        self.rounds = rounds
        self.noise = noise
        self.started = time.perf_counter()
        self.round_rows: list[dict[str, Any]] = []

    def aggregate_fit(self, server_round: int, results: Any, failures: Any):  # type: ignore[no-untyped-def]
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is None:
            return aggregated
        parameters, metrics_values = aggregated
        if parameters is None:
            return aggregated
        vector = parameters_to_ndarrays(parameters)[0]
        x, y = evaluation_data()
        scores = 1.0 / (1.0 + np.exp(-np.clip(x @ vector[:-1] + vector[-1], -30.0, 30.0)))
        row = {
            "round": server_round,
            "average_precision": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "brier": float(brier_score_loss(y, scores)),
            "ece": ece(y, scores),
            "replies_after_protocol": len(results),
            "failures": len(failures),
        }
        self.round_rows.append(row)
        if server_round == self.rounds:
            client_ap = []
            for client_id in range(20):
                client_x, client_y = client_data(client_id, self.design)
                if len(np.unique(client_y)) < 2:
                    continue
                client_scores = 1.0 / (
                    1.0
                    + np.exp(
                        -np.clip(
                            client_x @ vector[:-1] + vector[-1],
                            -30.0,
                            30.0,
                        )
                    )
                )
                client_ap.append(float(average_precision_score(client_y, client_scores)))
            dp_enabled = self.mode in {"dp", "dp_secagg"}
            privacy = None
            if dp_enabled:
                config = PrivacyConfig(
                    target_delta=1e-5,
                    population_size=20,
                    neighboring_relation=NeighboringRelation.ADD_OR_REMOVE_ONE,
                    sampling_method=SamplingMethod.NO_AMPLIFICATION,
                )
                accountant = RdpAccountant(config)
                event = GaussianPrivacyEvent(
                    noise_multiplier=self.noise, sample_size=20, population_size=20
                )
                accountant.compose(event, count=self.rounds)
                spent = accountant.get_privacy_spent(1e-5)
                privacy = {
                    "formal_privacy": True,
                    "epsilon": spent.epsilon,
                    "delta": spent.delta,
                    "num_releases": accountant.num_releases,
                    "accountant_class": "RdpAccountant",
                    "accountant_state": accountant.state_dict(),
                    "event_ledger": [
                        {
                            "noise_multiplier": self.noise,
                            "sample_size": 20,
                            "population_size": 20,
                            "count": self.rounds,
                            "sampling_method": "NO_AMPLIFICATION",
                            "neighboring_relation": "ADD_OR_REMOVE_ONE",
                        }
                    ],
                    "strategy_accountant_injection": (
                        "UNAVAILABLE_ON_LEGACY_WRAPPER_REQUIRED_BY_OFFICIAL_SECAGGPLUS_WORKFLOW"
                    ),
                }
            payload_bytes = 15 * 8 * 20 * self.rounds * 2
            output = {
                "status": "PASS_FLOWER_TRAINING",
                "mode": self.mode,
                "design": self.design,
                "unit": "SYNTHETIC_CLIENT_PARTITIONS",
                "rounds": self.rounds,
                "population_size": 20,
                "clients_per_round": 20,
                "sampling": "FULL_POPULATION_UNIFORM_FEDAVG",
                "aggregation_weight": "ONE_PER_SYNTHETIC_CLIENT_PARTITION",
                "noise_multiplier": self.noise if dp_enabled else 0.0,
                "clipping_norm": 1.0 if dp_enabled else None,
                "secagg_enabled": self.mode in {"secagg", "dp_secagg"},
                "secagg_completed": self.mode in {"secagg", "dp_secagg"},
                "round_metrics": self.round_rows,
                "final": row,
                "client_ap_std": float(np.std(client_ap)) if client_ap else None,
                "worst_supported_client_ap": min(client_ap) if client_ap else None,
                "model_update_bytes_per_client": 120,
                "communication_bytes_model_payload": payload_bytes,
                "protocol_overhead_bytes": None,
                "wall_seconds": time.perf_counter() - self.started,
                "privacy": privacy,
                "final_parameters": vector.tolist(),
                "metrics": metrics_values,
            }
            suffix = f"{self.mode}__{self.design}__noise_{self.noise:g}.json"
            path = RUNTIME / "runs/v7/federated" / suffix
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
        return aggregated


app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    mode = str(context.run_config["mode"])
    design = str(context.run_config["design"])
    rounds = int(context.run_config["num-server-rounds"])
    noise = float(context.run_config["noise-multiplier"])
    base = EvidenceFedAvg(
        mode=mode,
        design=design,
        rounds=rounds,
        noise=noise,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=20,
        min_available_clients=20,
        initial_parameters=ndarrays_to_parameters([np.zeros(15, dtype=np.float64)]),
    )
    strategy = (
        DifferentialPrivacyClientSideFixedClipping(
            base,
            noise_multiplier=noise,
            clipping_norm=float(context.run_config["clipping-norm"]),
            num_sampled_clients=20,
        )
        if mode in {"dp", "dp_secagg"}
        else base
    )
    legacy = LegacyContext(
        context=context,
        config=ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )
    workflow = (
        DefaultWorkflow(
            fit_workflow=SecAggPlusWorkflow(
                num_shares=int(context.run_config["num-shares"]),
                reconstruction_threshold=int(context.run_config["reconstruction-threshold"]),
                max_weight=1000.0,
                clipping_range=8.0,
                quantization_range=4194304,
                modulus_range=4294967296,
            )
        )
        if mode in {"secagg", "dp_secagg"}
        else DefaultWorkflow()
    )
    workflow(grid, legacy)
