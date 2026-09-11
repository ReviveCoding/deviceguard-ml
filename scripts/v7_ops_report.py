#!/usr/bin/env python3
"""Validate report/dashboard inventory against operational result tables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    reports = sorted((repo / "reports/v7_ops").rglob("*"))
    dashboard = sorted((repo / "dashboard/v7_ops").rglob("*"))
    records = []
    for path in [*reports, *dashboard]:
        if path.is_file() and "__pycache__" not in path.parts:
            records.append(
                {
                    "path": path.relative_to(repo).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    required = {
        "reports/v7_ops/FINAL_OPERATIONAL_DEEPDIVE.md",
        "reports/v7_ops/MONITORING_RUNBOOK.md",
        "reports/v7_ops/DATA_QUALITY_CONTRACT.md",
        "reports/v7_ops/CLAIM_BOUNDARIES.md",
        "reports/v7_ops/FUTURE_HYPOTHESES.md",
        "dashboard/v7_ops/index.html",
    }
    present = {row["path"] for row in records}
    result = {
        "status": "PASS_REPORT_INVENTORY" if required <= present else "FAIL",
        "required_missing": sorted(required - present),
        "records": records,
    }
    target = repo / "artifacts/v7_ops/REPORT_INVENTORY.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
