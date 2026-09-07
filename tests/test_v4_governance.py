from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path

import pytest

from deviceguard.governance import sha256_file
from deviceguard.v4_governance import (
    validate_feature_contracts,
    validate_locked_gate,
    validate_policy_qualification,
    validate_tabpfn_handoff,
    validate_temporal_roles,
)
from deviceguard.v4_models import locked_readout

REPO = Path(__file__).resolve().parents[1]


def _json(relative: str) -> dict:
    return json.loads((REPO / relative).read_text())


def test_v4_temporal_roles_are_strictly_separated() -> None:
    qa = _json("artifacts/v4/IEEE_CIS_DATA_QA.json")
    validate_temporal_roles(qa["role_summary"])
    assert sum(row["row_count"] for row in qa["role_summary"].values()) == 590_540


def test_v4_feature_contract_boundary() -> None:
    freeze = _json("FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json")
    validate_feature_contracts(freeze["feature_contracts"])
    broken = {name: list(values) for name, values in freeze["feature_contracts"].items()}
    broken["IEEE_EDGE"].append("V1")
    with pytest.raises(ValueError, match="escaped FULL"):
        validate_feature_contracts(broken)


def test_v4_model_specific_calibration_and_budget_utilization() -> None:
    policies = _json("artifacts/v4/POLICY_QUALIFICATION.json")
    validate_policy_qualification(policies, (0.001, 0.0025, 0.005, 0.01, 0.02))
    assert len({row["policy_artifact"] for row in policies.values()}) == len(policies)
    assert {row["calibrator"] for row in policies.values()} >= {"platt", "beta"}


def test_v4_locked_readout_requires_and_binds_final_freeze() -> None:
    source = inspect.getsource(locked_readout)
    assert source.index("if not freeze_b_path.is_file()") < source.index("locked_indices =")
    freeze_b = _json("FREEZE_MANIFEST_V4_IEEE_FINAL.json")
    locked = _json("artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json")
    validate_locked_gate(freeze_b, locked)
    assert locked["protocol_id"].endswith("-r2")
    assert (REPO / "artifacts/v4/attempt1/LOCKED_READOUT_FAILURE.json").is_file()


def test_v4_tabpfn_environment_handoff_and_non_disclosure() -> None:
    freeze = _json("FREEZE_MANIFEST_V4_TABPFN.json")
    result = _json("artifacts/v4/TABPFN_RESULT.json")
    validate_tabpfn_handoff(freeze)
    assert result["status"] == "BLOCKED_EXTERNAL_LICENSE_ACCEPTANCE"
    assert result["metrics"] is None
    assert freeze["authorization"]["credential_value_recorded"] is False
    serialized = json.dumps(freeze)
    assert "Bearer " not in serialized
    for row in freeze["inputs"].values():
        assert sha256_file(Path(row["path"])) == row["sha256"]


def test_v4_raw_data_and_credentials_are_excluded_from_git() -> None:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO, text=True).splitlines()
    assert not any(path.endswith((".csv", ".zip")) for path in tracked)
    assert "kaggle.json" in (REPO / ".gitignore").read_text()
    assert not any("auth_token" in path for path in tracked)


def test_v1_v2_v3_refs_and_files_remain_immutable() -> None:
    expected = {
        "v1-open-core-locked": "ec05451be5d9b4b0aab8593aea494ca321fc0725",
        "v2-advanced-locked": "dab2cfd9bbf51106a4d1ccaa1357111218bec4ac",
        "v3-external-closure-partial": "615668794324ef05bbbe71e5b21e9ed2abcde6f5",
    }
    for ref, commit in expected.items():
        actual = subprocess.check_output(
            ["git", "rev-parse", f"{ref}^{{}}"], cwd=REPO, text=True
        ).strip()
        assert actual == commit
    protected = [
        "FINAL_STATUS.md",
        "FREEZE_MANIFEST.json",
        "CLAIM_LEDGER.json",
        "DECISION_MEMO.md",
        "RESULTS_ANALYSIS.md",
        "FREEZE_MANIFEST_V2_OPEN_CORE.json",
        "artifacts/v2",
        "artifacts/v3",
        "reports/v2",
        "reports/v3",
        "configs/v2",
        "configs/v3",
    ]
    diff = subprocess.check_output(
        ["git", "diff", "--name-only", "v3-external-closure-partial", "--", *protected],
        cwd=REPO,
        text=True,
    )
    assert diff == ""


def test_v4_report_inventory_hashes() -> None:
    inventory = _json("artifacts/v4/REPORT_INVENTORY_V4.json")
    for relative, expected in inventory["files"].items():
        assert sha256_file(REPO / relative) == expected


def test_v4_governance_rejects_temporal_and_feature_defects() -> None:
    qa = _json("artifacts/v4/IEEE_CIS_DATA_QA.json")
    roles = json.loads(json.dumps(qa["role_summary"]))
    roles.pop("FIT")
    with pytest.raises(ValueError, match="incomplete"):
        validate_temporal_roles(roles)
    for field, value, message in (
        ("row_count", 0, "empty"),
        ("transaction_dt_min", 10**12, "invalid"),
    ):
        roles = json.loads(json.dumps(qa["role_summary"]))
        roles["FIT"][field] = value
        with pytest.raises(ValueError, match=message):
            validate_temporal_roles(roles)
    roles = json.loads(json.dumps(qa["role_summary"]))
    roles["VALIDATION"]["transaction_dt_min"] = roles["FIT"]["transaction_dt_max"]
    with pytest.raises(ValueError, match="overlap"):
        validate_temporal_roles(roles)

    freeze = _json("FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json")
    contracts = {name: list(values) for name, values in freeze["feature_contracts"].items()}
    contracts.pop("IEEE_MIN")
    with pytest.raises(ValueError, match="incomplete"):
        validate_feature_contracts(contracts)
    contracts = {name: list(values) for name, values in freeze["feature_contracts"].items()}
    contracts["IEEE_MIN"].append("not_in_edge")
    with pytest.raises(ValueError, match="not nested"):
        validate_feature_contracts(contracts)
    contracts = {name: list(values) for name, values in freeze["feature_contracts"].items()}
    contracts["IEEE_FULL"].append("isFraud")
    with pytest.raises(ValueError, match="leaked"):
        validate_feature_contracts(contracts)


def test_v4_governance_rejects_policy_and_handoff_defects() -> None:
    budgets = (0.001, 0.0025, 0.005, 0.01, 0.02)
    with pytest.raises(ValueError, match="no policies"):
        validate_policy_qualification({}, budgets)
    policies = _json("artifacts/v4/POLICY_QUALIFICATION.json")
    broken = json.loads(json.dumps(policies))
    broken["B1_LOGISTIC_IEEE_MIN"]["thresholds"].pop("0.01")
    with pytest.raises(ValueError, match="budget mismatch"):
        validate_policy_qualification(broken, budgets)
    broken = json.loads(json.dumps(policies))
    broken["B1_LOGISTIC_IEEE_MIN"]["minimum_budget_utilization"] = 0.5
    with pytest.raises(ValueError, match="policy failed"):
        validate_policy_qualification(broken, budgets)
    broken = json.loads(json.dumps(policies))
    broken["B1_LOGISTIC_IEEE_MIN"]["policy_artifact"] = broken["B2_XGBOOST_CUDA_IEEE_FULL"][
        "policy_artifact"
    ]
    with pytest.raises(ValueError, match="share"):
        validate_policy_qualification(broken, budgets)

    handoff = _json("FREEZE_MANIFEST_V4_TABPFN.json")
    for path, value, message in (
        (("configuration", "ignore_pretraining_limits"), True, "override"),
        (("input_contract",), "IEEE_FULL", "contract"),
        (("inputs", "LOCKED_FUTURE", "contains_labels"), True, "labels"),
        (("environment", "isolated_from_deviceguard_environment"), False, "isolated"),
    ):
        broken = json.loads(json.dumps(handoff))
        target = broken
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValueError, match=message):
            validate_tabpfn_handoff(broken)
    broken = json.loads(json.dumps(handoff))
    broken["authorization"]["weight_license_accepted"] = True
    with pytest.raises(ValueError, match="hash-bound"):
        validate_tabpfn_handoff(broken)


def test_v4_governance_rejects_locked_binding_defects() -> None:
    freeze_b = _json("FREEZE_MANIFEST_V4_IEEE_FINAL.json")
    locked = _json("artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json")
    broken_freeze = json.loads(json.dumps(freeze_b))
    broken_freeze["locked_readout_authorized"] = False
    with pytest.raises(ValueError, match="authorize"):
        validate_locked_gate(broken_freeze, locked)
    broken_freeze = json.loads(json.dumps(freeze_b))
    broken_freeze["locked_predictions_generated_before_freeze"] = True
    with pytest.raises(ValueError, match="pre-freeze"):
        validate_locked_gate(broken_freeze, locked)
    broken = json.loads(json.dumps(locked))
    broken["freeze_b_sha256"] = ""
    with pytest.raises(ValueError, match="not bound"):
        validate_locked_gate(freeze_b, broken)
    broken = json.loads(json.dumps(locked))
    first = next(iter(broken["results"].values()))
    first["prediction_role"] = "POLICY"
    with pytest.raises(ValueError, match="role mismatch"):
        validate_locked_gate(freeze_b, broken)
    broken = json.loads(json.dumps(locked))
    first = next(iter(broken["results"].values()))
    first["prediction_sha256"] = ""
    with pytest.raises(ValueError, match="hash absent"):
        validate_locked_gate(freeze_b, broken)
