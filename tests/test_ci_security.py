from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]


def git_environment() -> dict[str, str]:
    env = os.environ.copy()
    dot_git = ROOT / ".git"
    if dot_git.is_file() and os.name != "nt":
        raw = dot_git.read_text().strip().removeprefix("gitdir: ")
        if len(raw) > 2 and raw[1:3] == ":/":
            raw = f"/mnt/{raw[0].lower()}/{raw[3:]}"
        env.update(GIT_DIR=raw, GIT_WORK_TREE=str(ROOT))
    return env


def test_no_forbidden_tracked_contamination() -> None:
    paths = subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True, env=git_environment()
    ).splitlines()
    assert not [
        p
        for p in paths
        if p.lower().endswith((".pyc", ".pyo", ".zip", ".csv")) or "__pycache__" in p
    ]


def test_runner_token_is_never_echoed_or_embedded() -> None:
    text = "\n".join(
        p.read_text(errors="replace") for p in (ROOT / "scripts/ci").glob("*") if p.is_file()
    )
    assert not re.search(
        r"(?i)(write-(host|output)|echo).{0,40}(registration|runner)[_-]?token", text
    )
    assert not re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}", text)


def test_ci_claim_boundary() -> None:
    text = "\n".join(p.read_text(errors="replace") for p in (ROOT / "ci").rglob("*.*"))
    assert "on-device Apple validation" not in text and "Apple Pay runtime" not in text


def test_scientific_hashes_use_authoritative_git_blobs() -> None:
    import hashlib
    import json

    cases = [
        ("evidence/v7/V7_EVIDENCE_MANIFEST.json", "apple_handoff/v7/ModelRunner.swift"),
        ("evidence/v7_ops/EVIDENCE_MANIFEST.json", "dashboard/v7_ops/index.html"),
    ]
    for manifest_path, target in cases:
        manifest = json.loads((ROOT / manifest_path).read_text())
        records = manifest.get("records", manifest.get("repository_records", []))
        record = next(row for row in records if row["path"] == target)
        blob = subprocess.check_output(
            ["git", "show", f"HEAD:{target}"], cwd=ROOT, env=git_environment()
        )
        assert len(blob) == record["bytes"]
        assert hashlib.sha256(blob).hexdigest() == record["sha256"]


def test_full_evidence_gate_isolates_checkout_and_historical_suite() -> None:
    source = (ROOT / "scripts/ci/full_evidence_gate.py").read_text()
    assert 'env["PYTHONPATH"] = str(cwd / "src")' in source
    assert '"v7-wallet-operational-deepdive-repaired^{}"' in source
    assert 'legacy_ref = "refs/heads/v2-advanced-external"' in source
    assert 'run("full-pytest", [py, "-m", "pytest", "-q"], path)' in source
    assert 'run("v7-ops-preservation", [py, "scripts/v7_ops_verify.py"], path)' in source
