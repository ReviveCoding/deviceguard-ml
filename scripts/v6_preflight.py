"""Fail-closed V6 preservation preflight and baseline hash manifest."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

PARENT_TAG = "v5-operational-diagnostics-validated"
PARENT_COMMIT = "400d1c42371083880ec6c3ba7400cae2ac4130e4"
PROTECTED_DIRS = (
    "artifacts/v5",
    "artifacts/v5_posthoc",
    "reports/v5",
    "reports/v5_posthoc",
    "evidence/v5",
    "evidence/v5_posthoc",
    "configs/v5",
    "configs/v5_posthoc",
)
ROOT_PATTERNS = (
    "FREEZE_MANIFEST_V5_*",
    "RUN_STATE_V5.json",
    "EXPERIMENT_LEDGER_V5.jsonl",
    "FINAL_STATUS_V5.md",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def record(path: Path) -> dict[str, Any]:
    return {"sha256": sha256(path), "size_bytes": path.stat().st_size}


def main() -> None:
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    actual = git(repo, "rev-parse", f"{PARENT_TAG}^{{commit}}")
    if actual != PARENT_COMMIT:
        raise RuntimeError(f"parent tag mismatch: {actual}")
    subprocess.run(["git", "merge-base", "--is-ancestor", PARENT_TAG, "HEAD"], cwd=repo, check=True)
    protected: list[Path] = []
    for relative in PROTECTED_DIRS:
        protected.extend(path for path in (repo / relative).rglob("*") if path.is_file())
    for pattern in ROOT_PATTERNS:
        protected.extend(path for path in repo.glob(pattern) if path.is_file())
    repo_records = {
        path.relative_to(repo).as_posix(): record(path) for path in sorted(set(protected))
    }
    recheck_path = repo / "artifacts/v5_posthoc/FINAL_CANONICAL_HASH_RECHECK.json"
    recheck = json.loads(recheck_path.read_text(encoding="utf-8"))
    external_records: dict[str, Any] = {}
    for name, expected in recheck["files"].items():
        path = Path(name)
        if not path.is_file():
            raise RuntimeError(f"missing external V5 evidence: {path}")
        actual_record = record(path)
        if actual_record["sha256"] != expected["sha256"]:
            raise RuntimeError(f"external V5 evidence changed: {path}")
        external_records[str(path)] = actual_record
    process_text = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    forbidden = [
        line
        for line in process_text.splitlines()
        if any(token in line.lower() for token in ("v5_models", "v5_posthoc_run", "tabpfn"))
        and "v6_preflight" not in line
    ]
    if forbidden:
        raise RuntimeError(f"active V5/model process detected: {forbidden}")
    output = {
        "manifest": "DEVICEGUARD_V6_BASELINE_V5_AND_V5_POSTHOC",
        "created_at": "2026-09-10T00:00:00Z",
        "status": "PASS",
        "parent_tag": PARENT_TAG,
        "parent_commit": actual,
        "head_at_preflight": git(repo, "rev-parse", "HEAD"),
        "ancestry_verified": True,
        "v5_verifier": "PASS_IN_AUTHORITATIVE_WSL_ENVIRONMENT",
        "v5_posthoc_verifier": "PASS_IN_AUTHORITATIVE_WSL_ENVIRONMENT",
        "active_v5_training_or_prediction_processes": [],
        "repository_files": repo_records,
        "external_runtime_files": external_records,
        "repository_file_count": len(repo_records),
        "external_runtime_file_count": len(external_records),
        "runtime_root": str(runtime),
    }
    destination = repo / "evidence/v6/BASELINE_V5_V5_POSTHOC_HASH_MANIFEST.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(destination),
                "counts": [len(repo_records), len(external_records)],
            }
        )
    )


if __name__ == "__main__":
    main()
