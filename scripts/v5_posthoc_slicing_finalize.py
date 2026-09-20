"""Hash-manifest the incremental, aggregate-only V5 post-hoc package."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "artifacts/v5_posthoc/POSTHOC_SLICING_EVIDENCE_MANIFEST.json"
SOURCE_TAGS = {
    "v5-edge-controlled-external-validated": "be7e28c1cf69058e4235e655ec1d74206e9401cb",
    "v5-operational-diagnostics-validated": "400d1c42371083880ec6c3ba7400cae2ac4130e4",
}
FILES = (
    "scripts/v5_posthoc_slicing_audit.py",
    "scripts/v5_posthoc_slicing_reports.py",
    "scripts/v5_posthoc_slicing_figures.py",
    "scripts/v5_posthoc_slicing_finalize.py",
    "artifacts/v5_posthoc/CANONICAL_METRIC_TABLE.json",
    "artifacts/v5_posthoc/POSTHOC_INPUT_MANIFEST.json",
    "artifacts/v5_posthoc/AGGREGATE_FAILURE_AUDIT.json",
    "artifacts/v5_posthoc/PROSE_NUMBER_RECONCILIATION.json",
    "artifacts/v5_posthoc/POSTHOC_SLICING_CLAIM_LEDGER.json",
    "artifacts/v5_posthoc/POSTHOC_SLICING_FIGURE_MANIFEST.json",
    "reports/v5_posthoc/V5_RESULT_AUDIT.md",
    "reports/v5_posthoc/GAP_AUDIT.md",
    "reports/v5_posthoc/SLICE_SCORECARD.md",
    "reports/v5_posthoc/POLICY_AND_FRICTION_ANALYSIS.md",
    "reports/v5_posthoc/ERROR_ANALYSIS.md",
    "reports/v5_posthoc/AMOUNT_WEIGHTED_ANALYSIS.md",
    "reports/v5_posthoc/DRIFT_AND_OOD.md",
    "reports/v5_posthoc/OPERATIONAL_MONITORING_RUNBOOK.md",
    "reports/v5_posthoc/POSTHOC_EXECUTIVE_SUMMARY.md",
    "reports/v5_posthoc/PORTFOLIO_INTERPRETATION.md",
    "reports/v5_posthoc/figures/fn_fp_productcd_pareto.png",
    "reports/v5_posthoc/figures/fn_fp_productcd_pareto.pdf",
    "reports/v5_posthoc/figures/count_vs_amount_capture.png",
    "reports/v5_posthoc/figures/count_vs_amount_capture.pdf",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected() -> dict[str, Any]:
    for tag, commit in SOURCE_TAGS.items():
        actual = subprocess.check_output(
            ["git", "rev-parse", f"{tag}^{{}}"], cwd=REPO, text=True
        ).strip()
        if actual != commit:
            raise RuntimeError(f"source tag changed: {tag}")
    input_gate = json.loads((REPO / "artifacts/v5_posthoc/POSTHOC_INPUT_MANIFEST.json").read_text())
    claims = json.loads(
        (REPO / "artifacts/v5_posthoc/POSTHOC_SLICING_CLAIM_LEDGER.json").read_text()
    )
    if claims["sealed_decision"] != "INCONCLUSIVE_EDGE":
        raise RuntimeError("sealed decision changed in claim ledger")
    if claims["sealed_distillation_decision"] != "INCONCLUSIVE_DISTILLATION":
        raise RuntimeError("sealed distillation decision changed in claim ledger")
    for claim in claims["claims"]:
        if not (REPO / claim["source"]).is_file():
            raise RuntimeError(f"claim source missing: {claim['id']}")
    legacy_nonfinite: list[str] = []
    json.loads(
        (REPO / "artifacts/v5_posthoc/SLICE_DEFINITIONS.json").read_text(),
        parse_constant=lambda token: legacy_nonfinite.append(token),
    )
    return {
        "analysis_class": "POSTHOC_DIAGNOSTIC",
        "status": "PASS_FEASIBLE_AGGREGATE_AUDIT",
        "source_tags": SOURCE_TAGS,
        "row_level_status": input_gate["blocked_row_level_analysis"],
        "model_training_performed": False,
        "prediction_generation_performed": False,
        "sealed_decisions_changed": False,
        "legacy_json_interoperability": {
            "path": "artifacts/v5_posthoc/SLICE_DEFINITIONS.json",
            "nonstandard_nonfinite_tokens": sorted(set(legacy_nonfinite)),
            "strict_json": not legacy_nonfinite,
        },
        "files": {
            name: {"sha256": sha256(REPO / name), "size_bytes": (REPO / name).stat().st_size}
            for name in FILES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    record = expected()
    encoded = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()
    if args.write:
        MANIFEST.write_bytes(encoded)
    elif not MANIFEST.is_file() or MANIFEST.read_bytes() != encoded:
        raise RuntimeError("incremental post-hoc package hash mismatch")
    print(json.dumps({"status": record["status"], "files": len(record["files"])}))


if __name__ == "__main__":
    main()
