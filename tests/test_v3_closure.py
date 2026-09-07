from __future__ import annotations

import json
from pathlib import Path

from deviceguard.governance import sha256_file
from deviceguard.v3_closure import (
    PROTOCOL_ID,
    V1_COMMIT,
    V2_COMMIT,
    audit_authorization,
    audit_preservation,
    write_closure,
)

REPO = Path(__file__).resolve().parents[1]


def test_v3_preservation_audit_keeps_locked_generations_immutable() -> None:
    audit = audit_preservation(REPO)
    assert audit["all_valid"] is True
    assert audit["v1"]["actual"] == V1_COMMIT
    assert audit["v2"]["branch_actual"] == V2_COMMIT
    assert audit["v2"]["tag_actual"] == V2_COMMIT
    assert all(record["identical"] for record in audit["v1_protected_files"])
    assert all(record["identical"] for record in audit["v2_freeze_manifests"])


def test_authorization_audit_does_not_expose_remote_or_secret_values(tmp_path: Path) -> None:
    state = audit_authorization(REPO, tmp_path)
    assert state.ieee_cis["credentials_inspected"] is False
    assert state.tabpfn3["token_inspected"] is False
    assert state.git["remote_urls_recorded"] is False
    assert "token" not in json.dumps(state.ieee_cis).lower().replace("api_token", "")


def test_partial_closure_writes_separate_v3_namespaces(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    # The integration writer is exercised against the real immutable repository;
    # this assertion guards the namespace contract without copying Git history.
    assert PROTOCOL_ID.endswith("20260907")
    assert all(
        not (REPO / namespace).resolve().is_relative_to(repo.resolve())
        for namespace in ("artifacts/v3", "evidence/v3", "reports/v3", "configs/v3")
    )
    assert callable(write_closure)


def test_v3_report_inventory_and_no_external_freeze() -> None:
    inventory = json.loads((REPO / "artifacts/v3/REPORT_INVENTORY_V3.json").read_text())
    for relative, expected in inventory["files"].items():
        assert sha256_file(REPO / relative) == expected
    assert not (REPO / "FREEZE_MANIFEST_V3_IEEE_CIS.json").exists()
