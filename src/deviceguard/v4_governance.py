"""Pure validation gates for DeviceGuard v4 canonical artifacts."""

from __future__ import annotations

from typing import Any


def validate_temporal_roles(role_summary: dict[str, dict[str, Any]]) -> None:
    names = (
        "FIT",
        "VALIDATION",
        "CALIBRATION",
        "POLICY",
        "CANDIDATE_SELECTION",
        "LOCKED_FUTURE",
    )
    if set(role_summary) != set(names):
        raise ValueError("temporal roles are incomplete")
    previous_max: int | None = None
    for name in names:
        row = role_summary[name]
        if int(row["row_count"]) <= 0:
            raise ValueError(f"empty temporal role: {name}")
        current_min = int(row["transaction_dt_min"])
        current_max = int(row["transaction_dt_max"])
        if current_min > current_max:
            raise ValueError(f"invalid temporal range: {name}")
        if previous_max is not None and previous_max >= current_min:
            raise ValueError("temporal role ranges overlap")
        previous_max = current_max


def validate_feature_contracts(contracts: dict[str, list[str]]) -> None:
    if set(contracts) != {"IEEE_FULL", "IEEE_EDGE", "IEEE_MIN"}:
        raise ValueError("feature contracts are incomplete")
    full = set(contracts["IEEE_FULL"])
    edge = set(contracts["IEEE_EDGE"])
    minimum = set(contracts["IEEE_MIN"])
    if not minimum <= edge <= full:
        raise ValueError("feature contracts are not nested")
    forbidden_prefixes = ("V", "C", "D", "M", "id_")
    for name in edge:
        if name.startswith("id_") or (
            name.startswith(forbidden_prefixes[:4]) and name[1:].isdigit()
        ):
            raise ValueError(f"anonymous or identity feature escaped FULL: {name}")
    if {"TransactionID", "TransactionDT", "isFraud"} & full:
        raise ValueError("identifier, chronology, or label leaked into predictors")


def validate_policy_qualification(
    policies: dict[str, dict[str, Any]], budgets: tuple[float, ...]
) -> None:
    if not policies:
        raise ValueError("no policies")
    artifact_paths: set[str] = set()
    for name, row in policies.items():
        thresholds = {float(key) for key in row["thresholds"]}
        if thresholds != set(budgets):
            raise ValueError(f"threshold budget mismatch: {name}")
        if name.startswith("R0_"):
            continue
        if float(row["minimum_budget_utilization"]) < 0.80 or not row["qualified"]:
            raise ValueError(f"serious model policy failed: {name}")
        path = str(row["policy_artifact"])
        if path in artifact_paths:
            raise ValueError("models share a policy artifact")
        artifact_paths.add(path)


def validate_tabpfn_handoff(freeze: dict[str, Any]) -> None:
    if freeze["configuration"]["ignore_pretraining_limits"]:
        raise ValueError("TabPFN limit override is prohibited")
    if freeze["input_contract"] != "IEEE_EDGE":
        raise ValueError("unexpected frozen TabPFN contract")
    if freeze["inputs"]["LOCKED_FUTURE"]["contains_labels"]:
        raise ValueError("locked labels crossed into the isolated TabPFN handoff")
    if not freeze["environment"]["isolated_from_deviceguard_environment"]:
        raise ValueError("TabPFN environment is not isolated")
    if freeze["authorization"]["weight_license_accepted"] and not freeze["checkpoint_sha256"]:
        raise ValueError("authorized checkpoint is not hash-bound")


def validate_locked_gate(freeze_b: dict[str, Any], locked: dict[str, Any]) -> None:
    if not freeze_b.get("locked_readout_authorized"):
        raise ValueError("Freeze B did not authorize readout")
    if freeze_b.get("locked_predictions_generated_before_freeze") is not False:
        raise ValueError("pre-freeze locked prediction state is invalid")
    if locked["freeze_b_sha256"] == "":
        raise ValueError("locked result is not bound to Freeze B")
    for result in locked["results"].values():
        if result["prediction_role"] != "LOCKED_FUTURE":
            raise ValueError("prediction role mismatch")
        if not result["prediction_sha256"]:
            raise ValueError("prediction hash absent")
