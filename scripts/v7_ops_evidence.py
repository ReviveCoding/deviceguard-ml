#!/usr/bin/env python3
"""Capture parent/runtime preservation and build the V7 operations manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

BASE = "v7-wallet-privacy-deployment-diagnostics-validated"
TAGS = {
    "v5-edge-controlled-external-validated": "be7e28c1cf69058e4235e655ec1d74206e9401cb",
    "v5-operational-diagnostics-validated": "400d1c42371083880ec6c3ba7400cae2ac4130e4",
    "v6-wallet-edge-private-validated": "12a04143406f1bdfd6baa98882b9c6ef77c08d4d",
    "v6-wallet-edge-private-diagnostics-validated": "0018ad2d329c9cb2d59b505af8128d5efda4834d",
    "v6-wallet-edge-private-diagnostics-reproducibility-repaired": (
        "89af8e90a8affcee0dcac5922b775e29f28060aa"
    ),
    "v7-wallet-privacy-deployment-validated": "0f910d80a7cdf2d2ffa0a0a2b5538b57f45593df",
    BASE: "654a72963e2f348a1be6c28996ea787148803f5f",
    "v7-wallet-operational-deepdive-validated": "5debfc5680cbd9755335a483fe6203868e5617be",
}
ALLOWED = (
    "configs/v7_ops/",
    "artifacts/v7_ops/",
    "reports/v7_ops/",
    "evidence/v7_ops/",
    "dashboard/v7_ops/",
    "src/deviceguard/v7_ops/",
    "scripts/v7_ops_",
    "tests/test_v7_ops_",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_command(repo: Path) -> list[str]:
    command = ["git"]
    dot_git = repo / ".git"
    if dot_git.is_file():
        raw = dot_git.read_text().strip().removeprefix("gitdir: ")
        if len(raw) > 2 and raw[1:3] == ":/":
            raw = f"/mnt/{raw[0].lower()}/{raw[3:]}"
        command.extend([f"--git-dir={raw}", f"--work-tree={repo}"])
    return command


def git(repo: Path, *args: str) -> str:
    # Preserve the leading status column emitted by ``git status --porcelain``.
    return subprocess.check_output([*git_command(repo), *args], cwd=repo, text=True).rstrip()


def runtime_records(runtime: Path) -> list[dict[str, Any]]:
    paths = [
        runtime / "data/validated/v5/role_indices.npz",
        runtime / "data/curated/v5/labels.npy",
        runtime / "data/curated/v5/transaction_dt.npy",
        runtime / "data/curated/v5/transaction_id.npy",
        runtime / "data/curated/v5/ieee_edge_float32.npy",
        runtime / "data/validated/v4/train_transaction.parquet",
        runtime / "runs/v5/locked_predictions/catboost_edge.npz",
        runtime / "runs/v6/locked_scores/compact_mlp_distilled__LOCKED_FUTURE_V5.npy",
        runtime / "runs/v7/canonical_scores/v7_calibrated_scores.npz",
        runtime / "runs/v7/canonical_scores/xgboost_coreml_compat_raw.npy",
        runtime / "models/v7/xgboost_coreml_compat_v7.json",
        runtime / "runs/v7/external_predictions.npz",
        runtime / "data/v7/openml_42175_v1/CreditCardFraudDetection.arff",
    ]
    paths.extend(sorted((runtime / "runs/v7/federated").glob("*.json")))
    return [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)} for path in paths
    ]


def preservation(repo: Path, runtime: Path, phase: str) -> dict[str, Any]:
    target = repo / "evidence/v7_ops/PARENT_PRESERVATION.json"
    result = json.loads(target.read_text()) if target.exists() else {"audits": []}
    tags = {
        name: {"expected": expected, "actual": git(repo, "rev-parse", f"{name}^{{}}")}
        for name, expected in TAGS.items()
    }
    status = git(repo, "status", "--porcelain=v1", "--untracked-files=all").splitlines()
    paths = [line[3:].replace("\\", "/") for line in status if len(line) > 3]
    out_of_scope = [path for path in paths if not path.startswith(ALLOWED)]
    record = {
        "phase": phase,
        "tags": tags,
        "all_tags_match": all(row["expected"] == row["actual"] for row in tags.values()),
        "base_tree": git(repo, "rev-parse", f"{BASE}^{{tree}}"),
        "head": git(repo, "rev-parse", "HEAD"),
        "parent_worktree_out_of_scope_changes": out_of_scope,
        "runtime_records": runtime_records(runtime),
    }
    if result["audits"]:
        initial = result["audits"][0]
        record["runtime_bytes_unchanged_from_initial"] = (
            initial["runtime_records"] == record["runtime_records"]
        )
    result.update(
        {
            "status": "PASS_PARENT_AND_RUNTIME_BYTES_UNCHANGED"
            if record["all_tags_match"] and not out_of_scope
            else "FAIL",
            "base": BASE,
        }
    )
    result["audits"].append(record)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def manifest(repo: Path) -> dict[str, Any]:
    roots = [
        "configs/v7_ops",
        "artifacts/v7_ops",
        "reports/v7_ops",
        "evidence/v7_ops",
        "dashboard/v7_ops",
        "src/deviceguard/v7_ops",
    ]
    paths: list[Path] = []
    for root in roots:
        paths.extend(path for path in (repo / root).rglob("*") if path.is_file())
    paths.extend(repo.glob("scripts/v7_ops_*.py"))
    paths.extend(repo.glob("tests/test_v7_ops_*.py"))
    excluded = {
        repo / "evidence/v7_ops/EVIDENCE_MANIFEST.json",
        repo / "evidence/v7_ops/FINAL_VERIFICATION.json",
    }
    records = [
        {
            "path": path.relative_to(repo).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
        for path in sorted(set(paths) - excluded)
        if "__pycache__" not in path.parts
    ]
    result = {
        "status": "PASS_EVIDENCE_MANIFEST",
        "base": BASE,
        "record_count": len(records),
        "records": records,
    }
    target = repo / "evidence/v7_ops/EVIDENCE_MANIFEST.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def verify_preservation(repo: Path, runtime: Path) -> dict[str, Any]:
    """Verify parent bindings and runtime bytes without modifying tracked evidence."""
    recorded = json.loads((repo / "evidence/v7_ops/PARENT_PRESERVATION.json").read_text())
    initial_runtime = recorded["audits"][0]["runtime_records"]
    current_runtime = runtime_records(runtime)
    tags = {
        name: {"expected": expected, "actual": git(repo, "rev-parse", f"{name}^{{}}")}
        for name, expected in TAGS.items()
    }
    changed = git(repo, "diff", "--name-only", f"{BASE}..HEAD").splitlines()
    out_of_scope = [path for path in changed if not path.startswith(ALLOWED)]
    passed = (
        all(row["expected"] == row["actual"] for row in tags.values())
        and current_runtime == initial_runtime
        and not out_of_scope
    )
    return {
        "status": "PASS_READ_ONLY_PARENT_RUNTIME_PRESERVATION" if passed else "FAIL",
        "all_parent_tags_match": all(row["expected"] == row["actual"] for row in tags.values()),
        "runtime_records_verified": len(current_runtime),
        "runtime_bytes_unchanged_from_initial": current_runtime == initial_runtime,
        "out_of_scope_changed_paths": out_of_scope,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--phase", choices=("initial", "final"))
    modes.add_argument("--manifest", action="store_true")
    modes.add_argument("--verify-preservation", action="store_true")
    args = parser.parse_args()
    repo = Path(os.environ.get("DEVICEGUARD_REPO", Path.cwd())).resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    if args.phase:
        result = preservation(repo, runtime, args.phase)
    elif args.manifest:
        result = manifest(repo)
    else:
        result = verify_preservation(repo, runtime)
    print(json.dumps({"status": result["status"]}, indent=2))


if __name__ == "__main__":
    main()
