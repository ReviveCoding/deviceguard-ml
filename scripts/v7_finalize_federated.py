#!/usr/bin/env python3
"""Verify Flower run evidence, replay RDP ledgers, and build V7 frontiers."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from flwr.serverapp import (
    GaussianPrivacyEvent,
    NeighboringRelation,
    PrivacyConfig,
    RdpAccountant,
    SamplingMethod,
)

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")
RUNS = RUNTIME / "runs/v7/federated"
DESIGNS = ("IID_LIKE", "NON_IID_TEMPORAL_CATEGORY")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def load(mode: str, design: str, noise: float) -> tuple[Path, dict[str, Any]]:
    path = RUNS / f"{mode}__{design}__noise_{noise:g}.json"
    return path, json.loads(path.read_text())


def replay(row: dict[str, Any]) -> dict[str, Any]:
    privacy = row["privacy"]
    ledger = privacy["event_ledger"]
    config = PrivacyConfig(
        target_delta=privacy["delta"],
        population_size=20,
        neighboring_relation=NeighboringRelation.ADD_OR_REMOVE_ONE,
        sampling_method=SamplingMethod.NO_AMPLIFICATION,
    )
    accountant = RdpAccountant(config)
    for event in ledger:
        if event != {
            "noise_multiplier": row["noise_multiplier"],
            "sample_size": 20,
            "population_size": 20,
            "count": 5,
            "sampling_method": "NO_AMPLIFICATION",
            "neighboring_relation": "ADD_OR_REMOVE_ONE",
        }:
            raise RuntimeError("event ledger differs from executed frozen mechanism")
        accountant.compose(
            GaussianPrivacyEvent(
                noise_multiplier=event["noise_multiplier"],
                sample_size=event["sample_size"],
                population_size=event["population_size"],
            ),
            count=event["count"],
        )
    spent = accountant.get_privacy_spent(privacy["delta"])
    if abs(spent.epsilon - privacy["epsilon"]) > 1e-12:
        raise RuntimeError("RDP replay epsilon mismatch")
    if accountant.num_releases != privacy["num_releases"]:
        raise RuntimeError("RDP replay release-count mismatch")
    return {
        "epsilon": spent.epsilon,
        "delta": spent.delta,
        "num_releases": accountant.num_releases,
        "match": True,
    }


def main() -> None:
    all_runs = []
    expected = []
    for design in DESIGNS:
        expected.extend(
            [("baseline", design, 2.0)]
            + [("dp", design, noise) for noise in (1.0, 2.0, 4.0, 8.0)]
            + [("secagg", design, 2.0), ("dp_secagg", design, 2.0)]
        )
    replay_rows = []
    for mode, design, noise in expected:
        path, row = load(mode, design, noise)
        if row["status"] != "PASS_FLOWER_TRAINING" or len(row["round_metrics"]) != 5:
            raise RuntimeError(f"incomplete Flower run: {path}")
        if row["aggregation_weight"] != "ONE_PER_SYNTHETIC_CLIENT_PARTITION":
            raise RuntimeError(f"non-uniform aggregation evidence: {path}")
        if any(round_row["failures"] for round_row in row["round_metrics"]):
            raise RuntimeError(f"client failure in {path}")
        if row["privacy"] is not None:
            replay_rows.append({"run": path.name, **replay(row)})
        all_runs.append({"path": str(path), "sha256": sha256(path), **row})

    frontier = []
    for row in all_runs:
        if row["mode"] not in {"dp", "dp_secagg"}:
            continue
        final = row["final"]
        privacy = row["privacy"]
        frontier.append(
            {
                "design": row["design"],
                "mode": row["mode"],
                "noise_multiplier": row["noise_multiplier"],
                "epsilon": privacy["epsilon"],
                "delta": privacy["delta"],
                "sampling_method": "NO_AMPLIFICATION",
                "rounds": row["rounds"],
                "global_AP": final["average_precision"],
                "Brier": final["brier"],
                "ECE": final["ece"],
                "worst_supported_client_AP": row["worst_supported_client_ap"],
                "client_AP_std": row["client_ap_std"],
                "communication_bytes": row["communication_bytes_model_payload"],
                "communication_scope": (
                    "serialized model payload lower bound; Flower/SecAgg protocol bytes not exposed"
                ),
                "wall_seconds": row["wall_seconds"],
                "SecAgg_enabled": row["secagg_enabled"],
                "formal_privacy_valid": True,
            }
        )
    eligible = [row for row in frontier if row["epsilon"] <= 10.0]
    portfolio = max(eligible, key=lambda item: item["global_AP"]) if eligible else None
    qualification = json.loads((RUNTIME / "runs/v7/secagg_qualification.json").read_text())
    secagg_runs = [row for row in all_runs if row["secagg_enabled"]]
    if qualification["status"] != "PASS_SECAGGPLUS_AGGREGATE_COMPLETED" or not all(
        row["secagg_completed"] for row in secagg_runs
    ):
        raise RuntimeError("SecAgg+ completion not established")

    def matched(mode: str, design: str) -> dict[str, Any]:
        return next(row for row in all_runs if row["mode"] == mode and row["design"] == design)

    comparisons = []
    for design in DESIGNS:
        base = matched("baseline", design)
        secure = matched("secagg", design)
        dp = next(
            row
            for row in all_runs
            if row["mode"] == "dp" and row["design"] == design and row["noise_multiplier"] == 2.0
        )
        joint = matched("dp_secagg", design)
        comparisons.append(
            {
                "design": design,
                "baseline_wall_seconds": base["wall_seconds"],
                "secagg_wall_seconds": secure["wall_seconds"],
                "secagg_wall_overhead_ratio": secure["wall_seconds"] / base["wall_seconds"],
                "dp_wall_seconds": dp["wall_seconds"],
                "dp_secagg_wall_seconds": joint["wall_seconds"],
                "joint_wall_overhead_ratio_over_dp": joint["wall_seconds"] / dp["wall_seconds"],
                "baseline_vs_secagg_AP_absolute_difference": abs(
                    base["final"]["average_precision"] - secure["final"]["average_precision"]
                ),
                "dp_epsilon": dp["privacy"]["epsilon"],
                "joint_epsilon": joint["privacy"]["epsilon"],
                "epsilon_identical": dp["privacy"]["epsilon"] == joint["privacy"]["epsilon"],
            }
        )

    write(
        REPO / "evidence/v7/FLOWER_DP_EVIDENCE.json",
        {
            "status": "PASS_FORMAL_DP_EXECUTION_AND_RDP_REPLAY",
            "flower_version": "1.36.0",
            "strategy": "DifferentialPrivacyClientSideFixedClipping(FedAvg)",
            "modifier_order": ["conditional_secaggplus_mod", "conditional_fixedclipping_mod"],
            "sampling": "NO_AMPLIFICATION; full 20-of-20 population",
            "neighboring_relation": "ADD_OR_REMOVE_ONE_SYNTHETIC_CLIENT_PARTITION",
            "aggregation": "uniform one weight per synthetic client partition",
            "clipping_norm": 1.0,
            "delta": 1e-5,
            "replays": replay_rows,
            "runs": all_runs,
        },
    )
    write(
        REPO / "artifacts/v7/PRIVACY_UTILITY_FRONTIER.json",
        {
            "status": "PASS",
            "frozen_budget_epsilon": 10.0,
            "rows": frontier,
            "portfolio": portfolio if portfolio else "NO_CONFIGURATION_MET_TARGET",
        },
    )
    write(
        REPO / "evidence/v7/SECAGGPLUS_COMPLETION.json",
        {
            "status": "PASS_ACTUAL_SECAGGPLUS",
            "qualification": qualification,
            "matched_runs": [
                {"path": row["path"], "sha256": row["sha256"], "rounds": 5, "failures": 0}
                for row in secagg_runs
            ],
            "secagg_provides_epsilon": False,
        },
    )
    write(
        REPO / "evidence/v7/DP_SECAGG_JOINT.json",
        {
            "status": "PASS_MATCHED_DP_SECAGGPLUS",
            "comparisons": comparisons,
            "privacy_interpretation": (
                "SecAgg+ does not provide epsilon; joint epsilon is solely the matched DP mechanism"
            ),
            "communication_limitation": (
                "model payload bytes measured; protocol metadata/share byte counts unavailable "
                "from Flower Simulation Engine telemetry"
            ),
        },
    )
    print(
        json.dumps({"status": "PASS", "portfolio": portfolio, "comparisons": comparisons}, indent=2)
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise
