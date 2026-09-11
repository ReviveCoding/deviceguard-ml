"""Orchestrate sealed read-only evidence verifiers on the private WSL runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def run(label: str, args: list[str], cwd: Path = ROOT) -> dict[str, object]:
    result = subprocess.run(args, cwd=cwd, text=True, capture_output=True, check=False)
    if result.returncode:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"{label} failed")
    print(f"{label}: PASS")
    return {"name": label, "status": "PASS", "summary": result.stdout.strip()[-2000:]}


def runtime_snapshot() -> dict[str, str]:
    manifest = json.loads((ROOT / "evidence/v7/V7_EVIDENCE_MANIFEST.json").read_text())
    return {row["path"]: digest(Path(row["path"])) for row in manifest["external_runtime_records"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = runtime_snapshot()
    checks: list[dict[str, object]] = []
    py = sys.executable
    commands = [
        ("ruff-format", [py, "-m", "ruff", "format", "--check", "src", "tests", "scripts"]),
        ("ruff-check", [py, "-m", "ruff", "check", "src", "tests", "scripts"]),
        ("strict-mypy", [py, "-m", "mypy", "src/deviceguard"]),
        ("full-pytest", [py, "-m", "pytest", "-q"]),
        ("v5-canonical", [py, "scripts/v5_verify.py", "--verify"]),
        ("v5-posthoc", [py, "scripts/v5_posthoc_verify.py"]),
        ("v6-canonical", [py, "scripts/v6_verify.py", "--verify"]),
        ("v6-posthoc", [py, "scripts/v6_posthoc_verify.py", "--verify"]),
        ("v6-reproducibility-repair", [py, "scripts/v6_reproducibility_repair_verify.py"]),
        ("v7-canonical", [py, "scripts/v7_verify.py", "--verify"]),
        ("v7-ops-preservation", [py, "scripts/v7_ops_verify.py"]),
    ]
    for label, command in commands:
        checks.append(run(label, command))
    with tempfile.TemporaryDirectory(prefix="deviceguard-v7-posthoc-") as name:
        path = Path(name)
        subprocess.run(
            [
                "git",
                "worktree",
                "add",
                "--detach",
                str(path),
                "v7-wallet-privacy-deployment-diagnostics-validated",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        try:
            checks.append(run("v7-posthoc-sealed", [py, "scripts/v7_posthoc_verify.py"], path))
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(path)],
                cwd=ROOT,
                check=True,
                capture_output=True,
            )
    if before != runtime_snapshot():
        raise RuntimeError("sealed runtime mutation detected")
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    bad = [
        x
        for x in tracked
        if x.lower().endswith((".pyc", ".pyo", ".zip", ".csv")) or "__pycache__" in x
    ]
    if bad:
        raise RuntimeError(f"forbidden tracked artifacts: {bad}")
    summary = next(x["summary"] for x in checks if x["name"] == "full-pytest")
    match = re.search(r"(\d+) passed", str(summary))
    result = {
        "schema_version": 1,
        "status": "PASS",
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "checks": checks,
        "test_count": int(match.group(1)) if match else None,
        "runtime_record_count": len(before),
        "runtime_bytes_unchanged": True,
        "runner_labels": [
            "self-hosted",
            "Linux",
            "X64",
            "deviceguard",
            "rtx4090",
            "wsl",
            "evidence",
        ],
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
