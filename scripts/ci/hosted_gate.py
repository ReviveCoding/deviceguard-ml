"""Run the explicit repository-contained hosted test contract."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--platform", choices=("ubuntu", "windows"), required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    m = json.loads((ROOT / "configs/ci/HOSTED_TEST_MANIFEST.json").read_text())
    selected = m[a.platform]
    actual = {x.relative_to(ROOT).as_posix() for x in (ROOT / "tests").glob("test_*.py")}
    classified = set(m["ubuntu"]) | set(m["windows"]) | set(m["excluded"])
    if actual != classified:
        raise RuntimeError(f"hosted manifest mismatch: {sorted(actual ^ classified)}")
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    forbidden = [
        x
        for x in tracked
        if x.lower().endswith((".pyc", ".pyo", ".zip", ".csv")) or "__pycache__" in x
    ]
    if forbidden:
        raise RuntimeError(f"forbidden tracked files: {forbidden}")
    dashboard = (ROOT / "dashboard/v7_ops/index.html").read_text(encoding="utf-8")
    if dashboard.count("<button") != 17 or "SCENARIO_ONLY_NOT_REAL_DOLLARS" not in dashboard:
        raise RuntimeError("dashboard contract failed")
    subprocess.run([sys.executable, "-m", "pytest", "-q", *selected], cwd=ROOT, check=True)
    result = {
        "schema_version": 1,
        "status": "PASS",
        "contract": "HOSTED_HERMETIC",
        "platform": a.platform,
        "commit": os.getenv(
            "GITHUB_SHA",
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        ),
        "test_files": len(selected),
        "dashboard_pages": 17,
        "forbidden_tracked_files": 0,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
