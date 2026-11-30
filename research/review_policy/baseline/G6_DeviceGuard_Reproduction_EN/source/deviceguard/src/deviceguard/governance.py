"""Artifact hashing, atomic JSON, and append-only run records."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def git_revision(repo: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else "UNCOMMITTED_INITIAL_STATE"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, default=str) + "\n")


def experiment_record(
    experiment_id: str,
    status: str,
    phase: str,
    repo: Path,
    artifacts: list[str] | None = None,
    details: dict[str, Any] | None = None,
    failure: str | None = None,
) -> dict[str, Any]:
    timestamp = utc_now()
    return {
        "run_id": f"{experiment_id.lower()}-{timestamp.replace(':', '').replace('+', 'Z')}",
        "experiment_id": experiment_id,
        "phase": phase,
        "source_revision": git_revision(repo),
        "started_at": timestamp,
        "completed_at": timestamp,
        "status": status,
        "artifacts": artifacts or [],
        "details": details or {},
        "failure": failure,
    }
