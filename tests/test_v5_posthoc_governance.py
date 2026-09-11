from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPECTED_COMMIT = "be7e28c1cf69058e4235e655ec1d74206e9401cb"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _git(*args: str) -> str:
    environment = os.environ.copy()
    pointer = REPO / ".git"
    if os.name != "nt" and pointer.is_file():
        git_dir = pointer.read_text().strip().removeprefix("gitdir: ")
        match = re.match(r"^([A-Za-z]):/(.*)$", git_dir)
        if match:
            git_dir = f"/mnt/{match.group(1).lower()}/{match.group(2)}"
        environment.update({"GIT_DIR": git_dir, "GIT_WORK_TREE": str(REPO)})
    return subprocess.check_output(["git", *args], cwd=REPO, text=True, env=environment).strip()


def test_canonical_tag_and_starting_commit_identity() -> None:
    head = _git("rev-parse", "HEAD")
    tag = _git("rev-list", "-n", "1", "v5-edge-controlled-external-validated")
    # After finalization HEAD may be a diagnostics commit; canonical commit remains its parent.
    assert tag == EXPECTED_COMMIT
    ancestors = _git("rev-list", head).splitlines()
    assert EXPECTED_COMMIT in ancestors


def test_protocol_freeze_binding_and_claim_labels() -> None:
    freeze = json.loads((REPO / "configs/v5_posthoc/POSTHOC_DIAGNOSTICS_FREEZE.json").read_text())
    protocol = REPO / freeze["protocol_path"]
    assert _sha256(protocol) == freeze["protocol_sha256"]
    assert freeze["retraining_authorized"] is False
    allowed = set(json.loads(protocol.read_text())["claim_boundaries"]["allowed_classes"])
    assert allowed == {
        "DESCRIPTIVE_POSTHOC",
        "EXPLORATORY_POSTHOC",
        "OPERATIONAL_WHAT_IF",
        "V6_HYPOTHESIS",
    }


def test_baseline_canonical_hashes_unchanged_when_finalized() -> None:
    baseline_path = REPO / "artifacts/v5_posthoc/BASELINE_CANONICAL_HASH_MANIFEST.json"
    baseline = json.loads(baseline_path.read_text())
    # Windows verifies repository records; WSL-only records use the final verifier.
    checked = 0
    for name, record in baseline["files"].items():
        path = Path(name)
        if path.is_file():
            assert path.stat().st_size == record["size_bytes"]
            assert _sha256(path) == record["sha256"]
            checked += 1
    assert checked > 20


def test_posthoc_code_has_no_canonical_writer_invocation() -> None:
    paths = [
        *REPO.glob("scripts/v5_posthoc_*.py"),
        *list((REPO / "src/deviceguard/v5_posthoc").glob("*.py")),
    ]
    source = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    prohibited = (
        "develop_non_tabpfn(",
        "locked_predict_non_tabpfn(",
        "finalize(paths",
        'write_json(paths.repo / "artifacts/v5/CONTROLLED_EDGE_RESULTS.json"',
    )
    assert all(token not in source for token in prohibited)


def test_pipeline_writes_are_restricted_to_posthoc_namespaces() -> None:
    source = (REPO / "src/deviceguard/v5_posthoc/pipeline.py").read_text(encoding="utf-8")
    assert "artifacts/v5/CONTROLLED_EDGE_RESULTS.json" not in source
    assert "reports/v5/FINAL_TECHNICAL_REPORT.md" not in source
    assert "evidence/v5/CLAIM_LEDGER_V5.json" not in source


def test_final_claim_ledger_classes_if_present() -> None:
    path = REPO / "evidence/v5_posthoc/POSTHOC_CLAIM_LEDGER.json"
    if not path.exists():
        return
    ledger = json.loads(path.read_text())
    allowed = set(ledger["allowed_classes"])
    assert all(finding["class"] in allowed for finding in ledger["findings"])


def test_final_posthoc_verifier_if_manifest_present() -> None:
    manifest = REPO / "artifacts/v5_posthoc/POSTHOC_EVIDENCE_MANIFEST.json"
    if not manifest.exists():
        return
    import importlib.util

    verifier_path = REPO / "scripts/v5_posthoc_verify.py"
    spec = importlib.util.spec_from_file_location("v5_posthoc_verify", verifier_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.verify(REPO)
    assert result["status"] == "PASS"
