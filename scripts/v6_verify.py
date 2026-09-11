"""Write and verify the complete canonical V6 evidence manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from v6_reproducibility_repair_verify import (
    CANONICAL_SCOPE,
    CANONICAL_TAG,
    digest_bytes,
    is_transient_python_cache,
    tag_blob,
    validated_repair_exclusions,
)

PARENT = "400d1c42371083880ec6c3ba7400cae2ac4130e4"
REPORTS = (
    "EXECUTIVE_SUMMARY.md",
    "EDGE_DEPLOYMENT_REPORT.md",
    "COREML_CONVERSION_REPORT.md",
    "COMPRESSION_FRONTIER.md",
    "HOST_RESOURCE_REPORT.md",
    "NOVELTY_DETECTION_REPORT.md",
    "FN_RECOVERY_REPORT.md",
    "FEDERATED_LEARNING_REPORT.md",
    "PRIVACY_UTILITY_REPORT.md",
    "SECURE_AGGREGATION_REPORT.md",
    "COMMUNICATION_COST_REPORT.md",
    "APPLE_HANDOFF_REPORT.md",
    "LIMITATIONS.md",
    "RESUME_SAFE_BULLETS.md",
    "INTERVIEW_STORY.md",
    "REPRODUCIBILITY_HANDOFF.md",
)
HANDOFF = (
    "README.md",
    "MODEL_CONTRACT.md",
    "COREML_ARTIFACT_MANIFEST.json",
    "APPLE_RUNTIME_BLOCKERS.md",
    "ModelRunner.swift",
    "RiskDecisionExample.swift",
    "XCODE_VALIDATION_CHECKLIST.md",
    "PHYSICAL_DEVICE_BENCHMARK_PLAN.md",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.read_bytes())
    else:
        for item in sorted(value for value in path.rglob("*") if value.is_file()):
            digest.update(item.relative_to(path.parent).as_posix().encode())
            digest.update(item.read_bytes())
    return digest.hexdigest()


def record(path: Path) -> dict[str, Any]:
    return {"sha256": sha256(path), "size_bytes": path.stat().st_size}


def coreml_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    paths = (
        [path] if path.is_file() else sorted(value for value in path.rglob("*") if value.is_file())
    )
    for item in paths:
        digest.update(item.relative_to(path.parent).as_posix().encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def semantic(repo: Path, runtime: Path) -> dict[str, Any]:
    tag = subprocess.check_output(
        ["git", "rev-parse", "v5-operational-diagnostics-validated^{commit}"], cwd=repo, text=True
    ).strip()
    require(tag == PARENT, "parent tag moved")
    freeze_a = repo / "configs/v6/V6_FREEZE_A.json"
    freeze_b = repo / "configs/v6/V6_FREEZE_B.json"
    protocol = repo / "configs/v6/V6_PROTOCOL.json"
    a = json.loads(freeze_a.read_text())
    b = json.loads(freeze_b.read_text())
    require(a["protocol_sha256"] == sha256(protocol), "Freeze A protocol binding")
    require(b["freeze_a_sha256"] == sha256(freeze_a), "Freeze B binding")
    require(
        b["development_results_sha256"] == sha256(repo / "artifacts/v6/DEVELOPMENT_RESULTS.json"),
        "development binding",
    )
    canonical = json.loads((repo / "artifacts/v6/CANONICAL_RESULTS.json").read_text())
    require(canonical["freeze_b_sha256"] == sha256(freeze_b), "canonical Freeze B binding")
    require(
        canonical["evidence_class"] == "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
        "evidence class",
    )
    require(canonical["locked_readout_count"] == 1, "locked count")
    for name, expected in b["comparison_models"].items():
        path = (
            runtime
            / "models/v6"
            / (
                {
                    "logistic_regression": "logistic_regression.joblib",
                    "xgboost_edge_cuda": "xgboost_edge_cuda.ubj",
                    "compact_mlp_plain": "compact_mlp_plain.pt",
                    "compact_mlp_distilled": "compact_mlp_distilled.pt",
                }[name]
            )
        )
        require(sha256(path) == expected, f"model hash: {name}")
    for model, item in canonical["predictions"].items():
        require(sha256(Path(item["path"])) == item["sha256"], f"prediction: {model}")
    require(
        sha256(Path(canonical["novelty_prediction"]["path"]))
        == canonical["novelty_prediction"]["sha256"],
        "novelty prediction",
    )
    coreml = json.loads((repo / "artifacts/v6/COREML_ARTIFACT_MANIFEST.json").read_text())
    require(
        coreml["COREML_RUNTIME_EXECUTION"] == "BLOCKED_EXTERNAL_MACOS_REQUIRED",
        "Core ML runtime claim",
    )
    require(len(coreml["artifacts"]) >= 8, "Core ML artifact count")
    for name, item in coreml["artifacts"].items():
        require(
            coreml_sha256(Path(item["path"])) == item["sha256"],
            f"Core ML hash: {name}",
        )
    federated = json.loads((repo / "artifacts/v6/FEDERATED_CANONICAL_RESULTS.json").read_text())
    require(federated["unit"] == "SYNTHETIC_CLIENT_PARTITIONS", "FL unit")
    require(all(item["epsilon"] is None for item in federated["rows"]), "invalid epsilon")
    require(
        federated["secure_aggregation"]["successful_aggregate_verification"] is False,
        "SecAgg false claim",
    )
    for name in REPORTS:
        text = (repo / "reports/v6" / name).read_text()
        require(
            "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT" in text,
            f"report banner: {name}",
        )
    for name in HANDOFF:
        require((repo / "apple_handoff/v6" / name).is_file(), f"handoff: {name}")
    baseline = json.loads(
        (repo / "evidence/v6/BASELINE_V5_V5_POSTHOC_HASH_MANIFEST.json").read_text()
    )
    for relative, item in baseline["repository_files"].items():
        require(sha256(repo / relative) == item["sha256"], f"historical repo changed: {relative}")
    for name, item in baseline["external_runtime_files"].items():
        require(sha256(Path(name)) == item["sha256"], f"historical runtime changed: {name}")
    return {
        "status": "PASS",
        "reports": len(REPORTS),
        "coreml_artifacts": len(coreml["artifacts"]),
        "historical_repo_files": len(baseline["repository_files"]),
        "historical_runtime_files": len(baseline["external_runtime_files"]),
    }


def canonical_files(repo: Path, runtime: Path) -> list[Path]:
    roots = [
        repo / value
        for value in (
            "configs/v6",
            "artifacts/v6",
            "reports/v6",
            "evidence/v6",
            "apple_handoff/v6",
            "src/deviceguard/v6",
        )
    ]
    files = [
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file()
        and path.name != "V6_EVIDENCE_MANIFEST.json"
        and not is_transient_python_cache(path)
    ]
    files += [
        repo / value
        for value in ("RUN_STATE_V6.json", "EXPERIMENT_LEDGER_V6.jsonl", "FINAL_STATUS_V6.md")
    ]
    files += list(repo.glob("scripts/v6_*.py")) + list(repo.glob("tests/test_v6_*.py"))
    files += [
        path
        for root in (runtime / "models/v6", runtime / "runs/v6")
        for path in root.rglob("*")
        if path.is_file()
    ]
    return sorted(set(files))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.write_manifest == args.verify:
        raise SystemExit("choose exactly one mode")
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    checks = semantic(repo, runtime)
    destination = repo / "evidence/v6/V6_EVIDENCE_MANIFEST.json"
    if args.write_manifest:
        records = {}
        for path in canonical_files(repo, runtime):
            key = path.relative_to(repo).as_posix() if path.is_relative_to(repo) else str(path)
            records[key] = record(path)
        write = {
            "status": "PASS",
            "manifest": "DEVICEGUARD_V6_CANONICAL_EVIDENCE",
            "protocol_id": "deviceguard-v6-wallet-edge-private-20260910",
            "semantic_checks": checks,
            "files": records,
        }
        destination.write_text(json.dumps(write, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"status": "PASS", "files": len(records)}))
    else:
        manifest = json.loads(destination.read_text())
        require(manifest["status"] == "PASS", "manifest status")
        exclusions = validated_repair_exclusions(repo, manifest, CANONICAL_SCOPE)
        for name, item in manifest["files"].items():
            if name in exclusions:
                continue
            if name.startswith("/"):
                path = Path(name)
                require(
                    path.is_file() and path.stat().st_size == item["size_bytes"],
                    f"manifest size: {name}",
                )
                require(sha256(path) == item["sha256"], f"manifest hash: {name}")
            else:
                blob = tag_blob(repo, CANONICAL_TAG, name)
                require(
                    blob is not None and len(blob) == item["size_bytes"],
                    f"tagged manifest size: {name}",
                )
                require(digest_bytes(blob) == item["sha256"], f"tagged manifest hash: {name}")
        print(json.dumps({"status": "PASS", "files": len(manifest["files"]), **checks}))


if __name__ == "__main__":
    main()
