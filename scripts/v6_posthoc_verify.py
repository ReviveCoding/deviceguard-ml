"""Verify V6 post-hoc evidence and immutable canonical V6 preservation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from v6_reproducibility_repair_verify import (
    CANONICAL_SCOPE,
    CANONICAL_TAG,
    DIAGNOSTICS_TAG,
    POSTHOC_SCOPE,
    digest_bytes,
    is_transient_python_cache,
    tag_blob,
    validated_repair_exclusions,
)

COMMIT = "12a04143406f1bdfd6baa98882b9c6ef77c08d4d"
TAG = "v6-wallet-edge-private-validated"
TABLES = (
    "slice_metrics.parquet",
    "v5_v6_matched_slice_metrics.parquet",
    "model_disagreement.parquet",
    "novelty_cohorts.parquet",
    "drift_conditioned_novelty.parquet",
    "compression_calibration_frontier.parquet",
    "host_quality_frontier.parquet",
    "coreml_size_quality_frontier.parquet",
    "federated_privacy_frontier.parquet",
    "federated_round_convergence.parquet",
    "v5_v6_overall_comparison.parquet",
)
REPORTS = (
    "EXECUTIVE_SUMMARY.md",
    "MATCHED_V5_V6_DIAGNOSTICS.md",
    "NOVELTY_COHORT_DIAGNOSTICS.md",
    "DEPLOYMENT_QUALITY_FRONTIER.md",
    "FEDERATED_PRIVACY_DIAGNOSTICS.md",
    "MONITORING_SPECIFICATION.md",
    "LIMITATIONS.md",
    "RESUME_SAFE_BULLETS.md",
    "INTERVIEW_STORY.md",
    "REPRODUCIBILITY_HANDOFF.md",
    "FINAL_STATUS.md",
)
ALLOWED = {
    "DESCRIPTIVE_POSTHOC",
    "EXPLORATORY_POSTHOC",
    "OPERATIONAL_WHAT_IF",
    "DESCRIPTIVE_CROSS_GENERATION_POSTHOC",
    "V7_HYPOTHESIS",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    value.update(path.read_bytes())
    return value.hexdigest()


def record(path: Path) -> dict[str, Any]:
    return {"sha256": digest(path), "size_bytes": path.stat().st_size}


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def semantic(repo: Path) -> dict[str, Any]:
    actual = subprocess.check_output(
        ["git", "rev-parse", f"{TAG}^{{commit}}"], cwd=repo, text=True
    ).strip()
    require(actual == COMMIT, "canonical tag moved")
    protocol = repo / "configs/v6_posthoc/POSTHOC_DIAGNOSTICS_PROTOCOL.json"
    freeze = json.loads((repo / "configs/v6_posthoc/POSTHOC_DIAGNOSTICS_FREEZE.json").read_text())
    require(freeze["protocol_sha256"] == digest(protocol), "post-hoc protocol binding")
    binding_path = repo / "evidence/v6_posthoc/BASELINE_CANONICAL_V6_BINDING.json"
    require(
        freeze["baseline_canonical_binding_sha256"] == digest(binding_path), "canonical binding"
    )
    binding = json.loads(binding_path.read_text())
    canonical_manifest_path = repo / binding["canonical_manifest"]
    require(
        digest(canonical_manifest_path) == binding["canonical_manifest_sha256"],
        "canonical manifest hash",
    )
    canonical = json.loads(canonical_manifest_path.read_text())
    exclusions = validated_repair_exclusions(repo, canonical, CANONICAL_SCOPE)
    for name, item in canonical["files"].items():
        if name in exclusions:
            continue
        if name.startswith("/"):
            path = Path(name)
            require(
                path.is_file() and path.stat().st_size == item["size_bytes"],
                f"canonical size: {name}",
            )
            require(digest(path) == item["sha256"], f"canonical hash: {name}")
        else:
            blob = tag_blob(repo, CANONICAL_TAG, name)
            require(
                blob is not None and len(blob) == item["size_bytes"],
                f"tagged canonical size: {name}",
            )
            require(digest_bytes(blob) == item["sha256"], f"tagged canonical hash: {name}")
    for name in TABLES:
        import pandas as pd

        table = pd.read_parquet(repo / "artifacts/v6_posthoc" / name)
        require(not table.empty and "analysis_class" in table, f"post-hoc table: {name}")
        require(set(table["analysis_class"].dropna()).issubset(ALLOWED), f"analysis class: {name}")
        if "support_classification" in table:
            suppressed = table["support_classification"] == "SUPPRESS"
            require(table.loc[suppressed, "average_precision"].isna().all(), f"suppression: {name}")
    for name in REPORTS:
        text = (repo / "reports/v6_posthoc" / name).read_text()
        require("POSTHOC" in text and "canonical" in text.lower(), f"report banner: {name}")
    ledger = json.loads((repo / "evidence/v6_posthoc/POSTHOC_CLAIM_LEDGER.json").read_text())
    require(all(item["class"] in ALLOWED for item in ledger["findings"]), "claim class")
    return {
        "status": "PASS",
        "canonical_files_verified": len(canonical["files"]),
        "tables": len(TABLES),
        "reports": len(REPORTS),
    }


def files(repo: Path) -> list[Path]:
    roots = [
        repo / value
        for value in (
            "configs/v6_posthoc",
            "artifacts/v6_posthoc",
            "reports/v6_posthoc",
            "evidence/v6_posthoc",
            "dashboard/v6_posthoc",
            "src/deviceguard/v6_posthoc",
        )
    ]
    result = [
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file()
        and path.name != "POSTHOC_EVIDENCE_MANIFEST.json"
        and not is_transient_python_cache(path)
    ]
    result += list(repo.glob("scripts/v6_posthoc_*.py")) + list(
        repo.glob("tests/test_v6_posthoc_*.py")
    )
    return sorted(set(result))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.write_manifest == args.verify:
        raise SystemExit("choose exactly one mode")
    repo = Path.cwd().resolve()
    checks = semantic(repo)
    destination = repo / "evidence/v6_posthoc/POSTHOC_EVIDENCE_MANIFEST.json"
    if args.write_manifest:
        manifest = {
            "status": "PASS",
            "analysis_classes": sorted(ALLOWED),
            "semantic_checks": checks,
            "files": {path.relative_to(repo).as_posix(): record(path) for path in files(repo)},
        }
        destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"status": "PASS", "files": len(manifest["files"])}))
    else:
        manifest = json.loads(destination.read_text())
        exclusions = validated_repair_exclusions(repo, manifest, POSTHOC_SCOPE)
        for name, item in manifest["files"].items():
            if name in exclusions:
                continue
            blob = tag_blob(repo, DIAGNOSTICS_TAG, name)
            require(
                blob is not None and len(blob) == item["size_bytes"],
                f"tagged post-hoc size: {name}",
            )
            require(digest_bytes(blob) == item["sha256"], f"tagged post-hoc hash: {name}")
        print(json.dumps({**checks, "posthoc_files_verified": len(manifest["files"])}))


if __name__ == "__main__":
    main()
