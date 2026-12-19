from __future__ import annotations

import json
from pathlib import Path

import pytest

from deviceguard.config import Paths
from deviceguard.governance import sha256_file

REPO = Path(__file__).resolve().parents[1]


def test_manifest_schema_and_available_artifact_hashes() -> None:
    manifests = sorted((REPO / "data" / "manifests").glob("*.json"))
    assert manifests
    required = {
        "source",
        "source_revision",
        "sha256",
        "row_count",
        "columns",
        "target_semantics",
        "timestamp_semantics",
        "entity_semantics",
        "allowed_claims",
        "prohibited_claims",
    }
    for path in manifests:
        value = json.loads(path.read_text())
        assert required <= value.keys()
        artifact = Path(value["artifact_path"])
        if artifact.exists():
            assert sha256_file(artifact) == value["sha256"]


def test_claim_ledger_sources_and_prohibitions() -> None:
    ledger = json.loads((REPO / "CLAIM_LEDGER.json").read_text())
    identifiers = [claim["claim_id"] for claim in ledger["claims"]]
    assert len(identifiers) == len(set(identifiers))
    assert all(claim["status"] == "SUPPORTED" for claim in ledger["claims"])
    assert any("Apple" in claim for claim in ledger["unsupported_claims"])


def test_lifecycle_rollback_rehearsal() -> None:
    path = REPO / "artifacts" / "lifecycle.json"
    if not path.exists():
        pytest.skip("lifecycle evidence is generated outside CPU CI")
    lifecycle = json.loads(path.read_text())
    assert lifecycle["rollback_rehearsal"]["status"] == "PASS"
    assert lifecycle["rollback_rehearsal"]["restored_champion"] == lifecycle["champion"]


def test_backend_parity_evidence() -> None:
    path = REPO / "artifacts" / "systems_parity.json"
    if not path.exists():
        pytest.skip("systems evidence is generated outside CPU CI")
    systems = json.loads(path.read_text())
    assert len(systems["measurements"]) == 7
    assert all(item["rows_equal"] for item in systems["measurements"])
    assert all(item["ranking_equal"] for item in systems["measurements"])
    assert all(item["decision_equal"] for item in systems["measurements"])


def test_runtime_follows_current_home_and_explicit_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "local user"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("DEVICEGUARD_RUNTIME_ROOT", raising=False)
    assert Paths.from_environment().runtime == home / ".local/share/deviceguard-ml-runtime"

    override = tmp_path / "separate runtime"
    monkeypatch.setenv("DEVICEGUARD_RUNTIME_ROOT", str(override))
    assert Paths.from_environment().runtime == override
    assert not override.exists()
