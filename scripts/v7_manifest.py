#!/usr/bin/env python3
"""Seal canonical V7 repository and external-runtime evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")
REPO_ROOTS = (
    "configs/v7",
    "artifacts/v7",
    "reports/v7",
    "evidence/v7",
    "dashboard/v7",
    "apple_handoff/v7",
    "external_validation/v7",
    "federated_v7",
    "src/deviceguard/v7",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(roots: Iterable[Path]) -> list[Path]:
    return sorted(
        path
        for root in roots
        for path in ([root] if root.is_file() else root.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    )


def record(path: Path, domain: str, relative_to: Path | None = None) -> dict[str, Any]:
    return {
        "domain": domain,
        "path": str(path.relative_to(relative_to)) if relative_to else str(path),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def main() -> None:
    manifest_path = REPO / "evidence/v7/V7_EVIDENCE_MANIFEST.json"
    repo_files = [
        *files([REPO / root for root in REPO_ROOTS]),
        *sorted((REPO / "scripts").glob("v7_*.py")),
        *sorted((REPO / "tests").glob("test_v7_*.py")),
        REPO / "RUN_STATE_V7.json",
        REPO / "EXPERIMENT_LEDGER_V7.jsonl",
        REPO / "FINAL_STATUS_V7.md",
    ]
    repo_files = [path for path in repo_files if path != manifest_path]
    runtime_files = files(
        [
            RUNTIME / "models/v7",
            RUNTIME / "runs/v7",
            RUNTIME / "data/v7/openml_42175_v1/CreditCardFraudDetection.arff",
        ]
    )
    manifest = {
        "status": "SEALED_CANONICAL_V7",
        "scientific_parent": {
            "tag": "v6-wallet-edge-private-diagnostics-validated",
            "commit": "0018ad2d329c9cb2d59b505af8128d5efda4834d",
        },
        "reproducibility_parent": {
            "tag": "v6-wallet-edge-private-diagnostics-reproducibility-repaired",
            "commit": "89af8e90a8affcee0dcac5922b775e29f28060aa",
        },
        "repository_records": [record(path, "REPOSITORY", REPO) for path in repo_files],
        "external_runtime_records": [record(path, "EXTERNAL_RUNTIME") for path in runtime_files],
        "repository_record_count": len(repo_files),
        "external_runtime_record_count": len(runtime_files),
        "bytecode_excluded": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "sha256": digest(manifest_path),
                "repository_records": len(repo_files),
                "external_runtime_records": len(runtime_files),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
