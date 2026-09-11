#!/usr/bin/env python3
"""Seal V7 post-hoc operational diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
ROOTS = (
    "configs/v7_posthoc",
    "artifacts/v7_posthoc",
    "reports/v7_posthoc",
    "evidence/v7_posthoc",
    "dashboard/v7_posthoc",
    "src/deviceguard/v7_posthoc",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest = REPO / "evidence/v7_posthoc/POSTHOC_EVIDENCE_MANIFEST.json"
    paths = sorted(
        {
            path
            for root in ROOTS
            for path in (REPO / root).rglob("*")
            if path.is_file() and path != manifest and "__pycache__" not in path.parts
        }
        | set((REPO / "scripts").glob("v7_posthoc_*.py"))
        | set((REPO / "tests").glob("test_v7_posthoc_*.py"))
    )
    value = {
        "status": "SEALED_V7_POSTHOC",
        "canonical_tag": "v7-wallet-privacy-deployment-validated",
        "canonical_commit": "0f910d80a7cdf2d2ffa0a0a2b5538b57f45593df",
        "canonical_manifest_sha256": (
            "f3b02acc30c30ae20f4f7f20121dffc436af5a348b5688fe441c199c4a353e43"
        ),
        "records": [
            {
                "path": str(path.relative_to(REPO)),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
            for path in paths
        ],
        "record_count": len(paths),
        "canonical_files_modified": False,
        "retraining": False,
        "recalibration": False,
        "prediction_regeneration": False,
    }
    manifest.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": value["status"], "records": len(paths)}, indent=2))


if __name__ == "__main__":
    main()
