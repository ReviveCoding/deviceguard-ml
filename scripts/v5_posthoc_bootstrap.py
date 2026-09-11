"""Freeze post-hoc diagnostics and snapshot immutable canonical V5 evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_COMMIT = "be7e28c1cf69058e4235e655ec1d74206e9401cb"
EXPECTED_TAG = "v5-edge-controlled-external-validated"
PROTOCOL_ID = "deviceguard-v5-edge-controlled-external-20260907-r2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    environment = os.environ.copy()
    pointer = repo / ".git"
    if os.name != "nt" and pointer.is_file():
        git_dir = pointer.read_text(encoding="utf-8").strip().removeprefix("gitdir: ")
        match = re.match(r"^([A-Za-z]):/(.*)$", git_dir)
        if match:
            git_dir = f"/mnt/{match.group(1).lower()}/{match.group(2)}"
        environment.update({"GIT_DIR": git_dir, "GIT_WORK_TREE": str(repo)})
    return subprocess.check_output(["git", *args], cwd=repo, text=True, env=environment).strip()


def _record(path: Path) -> dict[str, Any]:
    return {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def canonical_paths(repo: Path) -> list[Path]:
    relative: set[Path] = set()
    for scope in ("artifacts/v5", "reports/v5", "evidence/v5", "configs/v5"):
        root = repo / scope
        relative.update(path.relative_to(repo) for path in root.rglob("*") if path.is_file())
    relative.update(
        Path(name)
        for name in (
            "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json",
            "FREEZE_MANIFEST_V5_DISTILLATION_TEACHER.json",
            "FREEZE_MANIFEST_V5_EDGE_FINAL.json",
            "RUN_STATE_V5.json",
            "EXPERIMENT_LEDGER_V5.jsonl",
            "FINAL_STATUS_V5.md",
        )
    )
    return sorted(repo / path for path in relative)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo = args.repo.resolve()
    head = _git(repo, "rev-parse", "HEAD")
    tag_commit = _git(repo, "rev-list", "-n", "1", EXPECTED_TAG)
    if head != EXPECTED_COMMIT or tag_commit != EXPECTED_COMMIT:
        raise RuntimeError(f"canonical identity mismatch: head={head}, tag={tag_commit}")
    if _git(repo, "status", "--porcelain"):
        allowed = {
            "?? configs/v5_posthoc/",
            "?? scripts/v5_posthoc_bootstrap.py",
        }
        status = set(_git(repo, "status", "--porcelain").splitlines())
        if not status.issubset(allowed):
            raise RuntimeError(f"unexpected pre-freeze worktree changes: {sorted(status)}")

    protocol_path = repo / "configs/v5_posthoc/POSTHOC_DIAGNOSTICS_PROTOCOL.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["created_before_diagnostic_readout"] is not True:
        raise RuntimeError("protocol ordering assertion missing")

    final_manifest = json.loads(
        (repo / "artifacts/v5/FINAL_EVIDENCE_MANIFEST.json").read_text(encoding="utf-8")
    )
    repo_files = canonical_paths(repo)
    runtime_files = sorted(
        Path(name) for name in final_manifest["files"] if not str(name).startswith(str(repo))
    )
    for path in [*repo_files, *runtime_files]:
        if not path.is_file():
            raise RuntimeError(f"missing canonical evidence: {path}")

    output = repo / "artifacts/v5_posthoc"
    output.mkdir(parents=True, exist_ok=True)
    baseline = {
        "analysis_class": "POSTHOC_DIAGNOSTIC_ONLY",
        "manifest": "BASELINE_CANONICAL_HASH_MANIFEST",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "canonical_commit": EXPECTED_COMMIT,
        "canonical_tag": EXPECTED_TAG,
        "canonical_protocol_id": PROTOCOL_ID,
        "existing_v5_verifier_status": "PASS",
        "files": {str(path): _record(path) for path in [*repo_files, *runtime_files]},
    }
    baseline_path = output / "BASELINE_CANONICAL_HASH_MANIFEST.json"
    baseline_path.write_text(
        json.dumps(baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    freeze = {
        "analysis_class": "POSTHOC_DIAGNOSTIC_ONLY",
        "freeze": "DEVICEGUARD_V5_POSTHOC_DIAGNOSTICS_FREEZE",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "canonical_commit": EXPECTED_COMMIT,
        "canonical_tag": EXPECTED_TAG,
        "canonical_protocol_id": PROTOCOL_ID,
        "canonical_decision": "INCONCLUSIVE_EDGE",
        "canonical_distillation_decision": "INCONCLUSIVE_DISTILLATION",
        "protocol_path": str(protocol_path.relative_to(repo)).replace("\\", "/"),
        "protocol_sha256": sha256_file(protocol_path),
        "baseline_manifest_path": str(baseline_path.relative_to(repo)).replace("\\", "/"),
        "baseline_manifest_sha256": sha256_file(baseline_path),
        "result_inspection_authorized": True,
        "retraining_authorized": False,
        "prediction_regeneration_authorized": False,
        "canonical_mutation_authorized": False,
    }
    freeze_path = repo / "configs/v5_posthoc/POSTHOC_DIAGNOSTICS_FREEZE.json"
    freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "files": len(baseline["files"]),
                "protocol_sha256": freeze["protocol_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
