from __future__ import annotations

import inspect
import json
from pathlib import Path

from deviceguard.governance import sha256_file
from deviceguard.v5_models import freeze_b, locked_predict_non_tabpfn

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_ID = "deviceguard-v5-edge-controlled-external-20260907-r2"


def _json(path: str) -> dict[str, object]:
    return json.loads((REPO / path).read_text())


def test_v5_recovery_and_successor_identity_are_preserved() -> None:
    recovery = _json("artifacts/v5/POWER_LOSS_RECOVERY_AUDIT.json")
    assert recovery["status"] == "PASS_RECOVERED_FRONTIER_IDENTIFIED"
    assert recovery["recovery_semantics"] == "CONTINUE_EXISTING_PROTOCOL_DO_NOT_RESTART"
    assert recovery["protocol_id"] == PROTOCOL_ID
    frontier = recovery["recovered_frontier"]
    assert isinstance(frontier, dict)
    assert frontier["training_required"] == []


def test_v5_freeze_b_is_current_bound_and_not_attempt1() -> None:
    freeze_b_path = REPO / "FREEZE_MANIFEST_V5_EDGE_FINAL.json"
    attempt1 = REPO / "artifacts/v5/attempt1_alignment_defect/FREEZE_MANIFEST_V5_EDGE_FINAL.json"
    freeze = json.loads(freeze_b_path.read_text())
    assert freeze["protocol_id"] == PROTOCOL_ID
    assert freeze["locked_predictions_generated_before_freeze"] is False
    assert freeze["locked_readout_authorized"] is True
    assert freeze_b_path.read_bytes() != attempt1.read_bytes()
    assert freeze["candidate_selection_sha256"] == sha256_file(
        REPO / "artifacts/v5/CANDIDATE_SELECTION_RESULTS.json"
    )
    assert freeze["policy_qualification_sha256"] == sha256_file(
        REPO / "artifacts/v5/POLICY_QUALIFICATION.json"
    )


def test_v5_locked_code_orders_freeze_gate_before_locked_index() -> None:
    non_tab = inspect.getsource(locked_predict_non_tabpfn)
    assert non_tab.index("locked_readout_authorized") < non_tab.index('roles["LOCKED_FUTURE_V5"]')
    assert "LOCKED_FUTURE_V5" not in inspect.getsource(freeze_b)
    tab_source = (REPO / "src/deviceguard/v5_tabpfn.py").read_text()
    develop_source = tab_source.split("def develop", 1)[1].split("def locked_predict", 1)[0]
    locked_source = tab_source.split("def locked_predict", 1)[1].split("def main", 1)[0]
    assert "LOCKED_FUTURE_V5" not in develop_source
    assert locked_source.index("locked_readout_authorized") < locked_source.index(
        'roles["LOCKED_FUTURE_V5"]'
    )


def test_v5_final_results_obey_frozen_statistics_and_claim_boundaries() -> None:
    result = _json("artifacts/v5/CONTROLLED_EDGE_RESULTS.json")
    assert result["protocol_id"] == PROTOCOL_ID
    assert result["evidence_class"] == ("PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT")
    assert result["best_controlled_edge_decision"] == "INCONCLUSIVE_EDGE"
    distillation = result["distillation"]
    assert isinstance(distillation, dict)
    assert distillation["decision"] == "INCONCLUSIVE_DISTILLATION"
    statistics = result["paired_statistics"]
    assert isinstance(statistics, dict)
    assert all(
        row["block_count"] == 24 and row["replicates"] == 1000 for row in statistics.values()
    )
    model_results = result["results"]
    assert isinstance(model_results, dict)
    assert all(len(row["temporal_slices"]) == 8 for row in model_results.values())
