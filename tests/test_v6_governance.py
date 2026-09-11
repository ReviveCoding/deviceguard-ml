from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v6_freeze_bindings_and_claim_class() -> None:
    repo = Path(__file__).parents[1]
    protocol = json.loads((repo / "configs/v6/V6_PROTOCOL.json").read_text())
    freeze_a = json.loads((repo / "configs/v6/V6_FREEZE_A.json").read_text())
    freeze_b = json.loads((repo / "configs/v6/V6_FREEZE_B.json").read_text())
    assert freeze_a["protocol_sha256"] == digest(repo / "configs/v6/V6_PROTOCOL.json")
    assert freeze_b["freeze_a_sha256"] == digest(repo / "configs/v6/V6_FREEZE_A.json")
    assert protocol["evidence_class"] == "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT"
    assert freeze_b["locked_results_generated_before_freeze"] is False


def test_v6_reports_have_claim_banner() -> None:
    repo = Path(__file__).parents[1]
    for path in (repo / "reports/v6").glob("*.md"):
        assert "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT" in path.read_text()


def test_no_formal_dp_or_secagg_overclaim() -> None:
    repo = Path(__file__).parents[1]
    result = json.loads((repo / "artifacts/v6/FEDERATED_CANONICAL_RESULTS.json").read_text())
    assert all(row["epsilon"] is None and row["formal_privacy"] is False for row in result["rows"])
    assert result["secure_aggregation"]["successful_aggregate_verification"] is False
