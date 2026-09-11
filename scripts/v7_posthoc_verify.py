#!/usr/bin/env python3
"""Fail-closed verification of V7 post-hoc operational diagnostics."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CANONICAL_COMMIT = "0f910d80a7cdf2d2ffa0a0a2b5538b57f45593df"
CANONICAL_MANIFEST_SHA = "f3b02acc30c30ae20f4f7f20121dffc436af5a348b5688fe441c199c4a353e43"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def git(*args: str) -> str:
    dot_git = REPO / ".git"
    command = ["git"]
    if dot_git.is_file():
        raw = dot_git.read_text().strip().removeprefix("gitdir: ")
        if len(raw) > 2 and raw[1:3] == ":/":
            raw = f"/mnt/{raw[0].lower()}/{raw[3:]}"
        command.extend([f"--git-dir={raw}", f"--work-tree={REPO}"])
    return subprocess.check_output([*command, *args], cwd=REPO, text=True).strip()


def main() -> None:
    require(
        git("rev-list", "-n", "1", "v7-wallet-privacy-deployment-validated") == CANONICAL_COMMIT,
        "canonical V7 tag moved",
    )
    require(
        digest(REPO / "evidence/v7/V7_EVIDENCE_MANIFEST.json") == CANONICAL_MANIFEST_SHA,
        "canonical V7 evidence manifest changed",
    )
    freeze = json.loads((REPO / "configs/v7_posthoc/POSTHOC_FREEZE.json").read_text())
    require(freeze["canonical_commit"] == CANONICAL_COMMIT, "post-hoc freeze canonical commit")
    require(freeze["no_retraining"], "retraining boundary")
    require(freeze["no_recalibration"], "recalibration boundary")
    require(freeze["no_prediction_regeneration"], "prediction boundary")
    manifest = json.loads((REPO / "evidence/v7_posthoc/POSTHOC_EVIDENCE_MANIFEST.json").read_text())
    for record in manifest["records"]:
        path = REPO / record["path"]
        require(path.is_file(), f"missing post-hoc evidence: {path}")
        require(path.stat().st_size == record["bytes"], f"size mismatch: {path}")
        require(digest(path) == record["sha256"], f"hash mismatch: {path}")
    diagnostics = json.loads(
        (REPO / "artifacts/v7_posthoc/OPERATIONAL_DIAGNOSTICS.json").read_text()
    )
    require(diagnostics["status"] == "PASS_DESCRIPTIVE_POSTHOC", "diagnostics status")
    require(not diagnostics["model_retrained"], "model retraining detected")
    require(not diagnostics["recalibrated"], "recalibration detected")
    require(not diagnostics["canonical_predictions_regenerated"], "prediction regeneration")
    smoke = json.loads((REPO / "evidence/v7_posthoc/DASHBOARD_RUNTIME_SMOKE.json").read_text())
    require(smoke["status"] == "PASS_DASHBOARD_RUNTIME_SMOKE", "dashboard smoke")
    require(not smoke["server_left_running"], "dashboard server left running")
    changed = git("diff", "--name-only", "v7-wallet-privacy-deployment-validated..HEAD")
    allowed = (
        "configs/v7_posthoc/",
        "artifacts/v7_posthoc/",
        "reports/v7_posthoc/",
        "evidence/v7_posthoc/",
        "dashboard/v7_posthoc/",
        "src/deviceguard/v7_posthoc/",
        "scripts/v7_posthoc_",
        "tests/test_v7_posthoc_",
    )
    unexpected = [path for path in changed.splitlines() if not path.startswith(allowed)]
    require(not unexpected, f"canonical or out-of-scope files changed: {unexpected}")
    print(
        json.dumps(
            {
                "status": "PASS_V7_POSTHOC_VERIFICATION",
                "records": manifest["record_count"],
                "canonical_files_modified": False,
                "dashboard_runtime_smoke": "PASS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise
