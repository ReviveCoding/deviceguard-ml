"""Verify complete V5 post-hoc evidence and canonical byte preservation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

ANALYSIS_CLASS = "POSTHOC_DIAGNOSTIC_ONLY"
REQUIRED_TABLES = (
    "slice_metrics.parquet",
    "temporal_slice_metrics.parquet",
    "amount_slice_metrics.parquet",
    "categorical_slice_metrics.parquet",
    "missingness_metrics.parquet",
    "intersection_slice_metrics.parquet",
    "false_positive_cases.parquet",
    "false_negative_cases.parquet",
    "disagreement_metrics.parquet",
    "calibration_metrics.parquet",
    "operational_frontier.parquet",
    "feature_drift.parquet",
    "score_drift.parquet",
    "attribution_metrics.parquet",
)
REQUIRED_REPORTS = (
    "EXECUTIVE_SUMMARY.md",
    "TEMPORAL_DIAGNOSTICS.md",
    "SLICE_ANALYSIS.md",
    "FAILURE_ANALYSIS.md",
    "MODEL_DISAGREEMENT.md",
    "CALIBRATION_ANALYSIS.md",
    "OPERATIONAL_FRONTIER.md",
    "DRIFT_MONITORING_REPORT.md",
    "ATTRIBUTION_ANALYSIS.md",
    "MIX_SHIFT_DECOMPOSITION.md",
    "MONITORING_SPECIFICATION.md",
    "V6_HYPOTHESES.md",
    "RESUME_SAFE_BULLETS.md",
    "INTERVIEW_STORY.md",
    "REPRODUCIBILITY_HANDOFF.md",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify(repo: Path) -> dict[str, Any]:
    artifacts = repo / "artifacts/v5_posthoc"
    manifest = _json(artifacts / "POSTHOC_EVIDENCE_MANIFEST.json")
    if manifest["status"] != "PASS" or manifest["analysis_class"] != ANALYSIS_CLASS:
        raise RuntimeError("invalid post-hoc manifest status/class")
    for relative, record in manifest["files"].items():
        path = repo / relative
        if not path.is_file() or path.stat().st_size != record["size_bytes"]:
            raise RuntimeError(f"missing or size-mismatched post-hoc file: {relative}")
        if _sha256(path) != record["sha256"]:
            raise RuntimeError(f"post-hoc evidence hash mismatch: {relative}")
    recheck = _json(artifacts / "FINAL_CANONICAL_HASH_RECHECK.json")
    if recheck["status"] != "PASS" or not recheck["byte_identical"] or recheck["mismatches"]:
        raise RuntimeError("canonical preservation recheck failed")
    for name, record in recheck["files"].items():
        path = Path(name)
        if not path.is_file() or _sha256(path) != record["sha256"]:
            raise RuntimeError(f"canonical file changed after final recheck: {name}")
    for name in REQUIRED_TABLES:
        path = artifacts / name
        if not path.is_file():
            raise RuntimeError(f"missing required table: {name}")
        table = pd.read_parquet(path)
        if table.empty or "analysis_class" not in table:
            raise RuntimeError(f"empty or unlabeled table: {name}")
        if set(table["analysis_class"].dropna()) != {ANALYSIS_CLASS}:
            raise RuntimeError(f"invalid analysis class: {name}")
    slices = pd.read_parquet(artifacts / "slice_metrics.parquet")
    required_support = {
        "n",
        "fraud_count",
        "legitimate_count",
        "fraud_prevalence",
        "support_classification",
    }
    if not required_support.issubset(slices.columns):
        raise RuntimeError("slice support fields incomplete")
    suppressed = slices["support_classification"] == "SUPPRESS"
    if slices.loc[suppressed, "average_precision"].notna().any():
        raise RuntimeError("suppressed slice metrics were exposed")
    for name in REQUIRED_REPORTS:
        text = (repo / "reports/v5_posthoc" / name).read_text(encoding="utf-8")
        if ANALYSIS_CLASS not in text or "INCONCLUSIVE_EDGE" not in text:
            raise RuntimeError(f"report claim-boundary banner missing: {name}")
    ledger = _json(repo / "evidence/v5_posthoc/POSTHOC_CLAIM_LEDGER.json")
    allowed = set(ledger["allowed_classes"])
    if any(finding["class"] not in allowed for finding in ledger["findings"]):
        raise RuntimeError("claim ledger has an invalid class")
    return {
        "status": "PASS",
        "posthoc_files_verified": len(manifest["files"]),
        "canonical_files_verified": recheck["files_checked"],
        "required_tables_verified": len(REQUIRED_TABLES),
        "required_reports_verified": len(REQUIRED_REPORTS),
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path.cwd()), indent=2, sort_keys=True))
