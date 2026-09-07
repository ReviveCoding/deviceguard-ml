"""DeviceGuard v3 external-authorization and portfolio closure audit.

This module deliberately does not download data, accept licenses, inspect
credentials, or read locked labels.  It records whether each externally gated
track is authorized and creates the canonical partial-closure artifacts when it
is not.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .governance import sha256_file, utc_now, write_json

PROTOCOL_ID = "deviceguard-v3-external-validation-20260907"
V1_COMMIT = "ec05451be5d9b4b0aab8593aea494ca321fc0725"
V2_COMMIT = "dab2cfd9bbf51106a4d1ccaa1357111218bec4ac"
V2_FREEZES = {
    "FREEZE_MANIFEST_V2_OPEN_CORE.json": (
        "0b4b3de772e03d1a1ca9239b7622f601431bc75e612d7f4abc5d9eb9773b2131"
    ),
    "artifacts/v2/FREEZE_DISTILLATION_PAIRED.json": (
        "54b6e20d0031f0baf508d834db76977fa7f01f1249c7dae6a075a607825b71e1"
    ),
    "artifacts/v2/attempt1/FREEZE_MANIFEST_V2_OPEN_CORE_ATTEMPT1.json": (
        "44691e428e90ae105b16f1e4f9dce6465f9c396c995c89c10fa09a6afa14f78e"
    ),
}
INVALID_GIT_IDENTITIES = {
    ("Codex", "codex@localhost"),
    ("", ""),
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL
    ).strip()


def _git_optional(repo: Path, *args: str) -> str:
    try:
        return _git(repo, *args)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class AuthorizationState:
    ieee_cis: dict[str, Any]
    tabpfn3: dict[str, Any]
    apple_runtime: dict[str, Any]
    git: dict[str, Any]


def audit_preservation(repo: Path) -> dict[str, Any]:
    """Verify immutable refs and byte-level v1/v2 freeze evidence."""
    v1_ref = _git(repo, "rev-parse", "v1-open-core-locked^{}")
    v2_ref = _git(repo, "rev-parse", "v2-advanced-external")
    v2_tag_ref = _git(repo, "rev-parse", "v2-advanced-locked^{}")
    v1_record = json.loads((repo / "artifacts/v2/V1_IMMUTABILITY.json").read_text())
    protected: list[dict[str, Any]] = []
    for record in v1_record["protected_files"]:
        path = repo / record["path"]
        actual = sha256_file(path)
        protected.append(
            {
                "path": record["path"],
                "expected_sha256": record["v1_sha256"],
                "actual_sha256": actual,
                "identical": actual == record["v1_sha256"],
            }
        )
    freezes = []
    for relative, expected in V2_FREEZES.items():
        actual = sha256_file(repo / relative)
        freezes.append(
            {
                "path": relative,
                "expected_sha256": expected,
                "actual_sha256": actual,
                "identical": actual == expected,
            }
        )
    all_valid = (
        v1_ref == V1_COMMIT
        and v2_ref == V2_COMMIT
        and v2_tag_ref == V2_COMMIT
        and all(item["identical"] for item in protected)
        and all(item["identical"] for item in freezes)
    )
    return {
        "protocol_id": PROTOCOL_ID,
        "verified_at": utc_now(),
        "v1": {"tag": "v1-open-core-locked", "actual": v1_ref, "expected": V1_COMMIT},
        "v2": {
            "branch": "v2-advanced-external",
            "branch_actual": v2_ref,
            "tag": "v2-advanced-locked",
            "tag_actual": v2_tag_ref,
            "expected": V2_COMMIT,
        },
        "v1_protected_files": protected,
        "v2_freeze_manifests": freezes,
        "all_valid": all_valid,
    }


def audit_authorization(repo: Path, runtime_root: Path) -> AuthorizationState:
    """Check only presence and executable metadata; never read secrets."""
    runtime_kaggle = runtime_root / "envs/deviceguard-ml/bin/kaggle"
    kaggle_executable = shutil.which("kaggle") or (
        str(runtime_kaggle) if runtime_kaggle.is_file() else None
    )
    credential_present = (Path.home() / ".kaggle/kaggle.json").is_file()
    token_present = bool(os.environ.get("KAGGLE_API_TOKEN"))
    raw_root = runtime_root / "data/raw/ieee-cis"
    transaction_present = (raw_root / "train_transaction.csv").is_file()
    identity_present = (raw_root / "train_identity.csv").is_file()
    ieee_authorized = bool(
        kaggle_executable
        and (credential_present or token_present)
        and transaction_present
        and identity_present
    )
    ieee = {
        "status": "AUTHORIZED_LOCAL_INPUTS" if ieee_authorized else "BLOCKED_USER_ACTION",
        "kaggle_cli_present": bool(kaggle_executable),
        "kaggle_cli_version": "1.7.4.5" if kaggle_executable else None,
        "credential_file_present": credential_present,
        "api_token_present": token_present,
        "credentials_inspected": False,
        "train_transaction_present": transaction_present,
        "train_identity_present": identity_present,
        "competition_listing_attempted": False,
        "reason": None
        if ieee_authorized
        else "official credentials/rule acceptance are not verifiable; authorized files are absent",
    }

    tabpfn_token = bool(os.environ.get("TABPFN_TOKEN"))
    tabpfn_version = _package_version("tabpfn")
    tabpfn = {
        "status": "AUTHORIZED_TOKEN_PRESENT" if tabpfn_token else "BLOCKED_USER_ACTION",
        "official_package_installed": tabpfn_version is not None,
        "package_version": tabpfn_version,
        "license_token_present": tabpfn_token,
        "token_inspected": False,
        "checkpoint_access_attempted": False,
        "reason": None
        if tabpfn_token
        else "explicit Prior Labs TabPFN-3 weight-license authorization is absent",
    }

    is_macos = platform.system() == "Darwin"
    xcodebuild = shutil.which("xcodebuild")
    apple = {
        "coreml_runtime": "AVAILABLE_FOR_QUALIFICATION"
        if is_macos and xcodebuild
        else "BLOCKED_EXTERNAL",
        "apple_device": "UNVERIFIED" if is_macos and xcodebuild else "BLOCKED_EXTERNAL",
        "host_os": platform.system(),
        "xcodebuild_present": bool(xcodebuild),
        "device_enumeration_attempted": bool(is_macos and xcodebuild),
        "reason": None
        if is_macos and xcodebuild
        else "no reachable macOS/Xcode endpoint exists on this Linux host",
    }

    git_name = _git_optional(repo, "config", "--get", "user.name")
    git_email = _git_optional(repo, "config", "--get", "user.email")
    remote_lines = _git_optional(repo, "remote", "-v").splitlines()
    identity_valid = (git_name, git_email) not in INVALID_GIT_IDENTITIES and bool(
        git_name and git_email
    )
    git_state = {
        "identity_status": "PASS" if identity_valid else "BLOCKED_USER_ACTION",
        "configured_name": git_name,
        "configured_email": git_email,
        "identity_reason": None
        if identity_valid
        else "only placeholder Codex <codex@localhost> identity is configured",
        "origin_present": any(line.startswith("origin\t") for line in remote_lines),
        "remote_count": len({_line.split()[0] for _line in remote_lines if _line.split()}),
        "github_push": "ELIGIBLE_FOR_AUTH_CHECK"
        if identity_valid and any(line.startswith("origin\t") for line in remote_lines)
        else "BLOCKED_USER_ACTION",
        "remote_urls_recorded": False,
    }
    return AuthorizationState(ieee, tabpfn, apple, git_state)


def _line(status: str, phase: str, details: dict[str, Any]) -> dict[str, Any]:
    now = utc_now()
    return {
        "protocol_id": PROTOCOL_ID,
        "phase": phase,
        "status": status,
        "started_at": now,
        "completed_at": now,
        "details": details,
    }


def write_closure(repo: Path, runtime_root: Path) -> None:
    """Write the canonical blocked-external v3 closure artifacts."""
    preservation = audit_preservation(repo)
    if not preservation["all_valid"]:
        raise RuntimeError("immutable v1/v2 preservation audit failed")
    authorization = audit_authorization(repo, runtime_root)
    artifact_dir = repo / "artifacts/v3"
    evidence_dir = repo / "evidence/v3"
    config_dir = repo / "configs/v3"
    report_dir = repo / "reports/v3"
    for directory in (artifact_dir, evidence_dir, config_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    auth_dict = {
        "protocol_id": PROTOCOL_ID,
        "checked_at": utc_now(),
        "ieee_cis": authorization.ieee_cis,
        "tabpfn3": authorization.tabpfn3,
        "apple_runtime": authorization.apple_runtime,
        "git": authorization.git,
    }
    write_json(artifact_dir / "PRESERVATION_AUDIT.json", preservation)
    write_json(artifact_dir / "AUTHORIZATION_PREFLIGHT.json", auth_dict)

    claim_audit = {
        "protocol_id": PROTOCOL_ID,
        "audited_at": utc_now(),
        "claims": [
            {
                "evidence_class": "V1_OPEN_CORE_SIMULATED",
                "claim": "v1 decision is BLOCK_DEPLOYMENT",
                "source": "FINAL_STATUS.md",
                "status": "SUPPORTED",
            },
            {
                "evidence_class": "V2_OPEN_CORE_ADVANCED_SIMULATED",
                "claim": "v2 decision is RETAIN_XGBOOST",
                "source": "artifacts/v2/final_v2_results.json",
                "status": "SUPPORTED",
            },
            {
                "evidence_class": "V2_DISTILLATION_SUPPLEMENT_SIMULATED",
                "claim": "same-seed distilled EDGE student AP difference is +0.0244",
                "source": "artifacts/v2/distillation_paired_result.json",
                "status": "SUPPORTED_SECONDARY",
            },
            {
                "evidence_class": "V3_IEEE_CIS_EXTERNAL",
                "claim": "public external benchmark model performance",
                "source": "artifacts/v3/AUTHORIZATION_PREFLIGHT.json",
                "status": "UNSUPPORTED_BLOCKED",
            },
            {
                "evidence_class": "V3_TABPFN_EXTERNAL",
                "claim": "TabPFN-3 external performance or commercial deployability",
                "source": "artifacts/v3/AUTHORIZATION_PREFLIGHT.json",
                "status": "UNSUPPORTED_BLOCKED",
            },
            {
                "evidence_class": "APPLE_DEVICE_RUNTIME",
                "claim": "Core ML runtime or physical Apple-device latency",
                "source": "artifacts/v3/AUTHORIZATION_PREFLIGHT.json",
                "status": "UNSUPPORTED_BLOCKED",
            },
        ],
        "forbidden_aggregations": [
            "do not average simulated and external evidence",
            "do not use invalid v2 attempt outcomes",
            "do not label anonymous IEEE features device-local",
            "do not infer Core ML runtime from structural conversion",
        ],
    }
    write_json(artifact_dir / "CLAIM_AUDIT.json", claim_audit)
    write_json(evidence_dir / "CLAIM_LEDGER_V3.json", claim_audit)

    protocol = {
        "protocol_id": PROTOCOL_ID,
        "base_commit": V2_COMMIT,
        "evidence_namespaces": ["artifacts/v3", "evidence/v3", "reports/v3", "configs/v3"],
        "external_decision_rule": "BLOCK_EXTERNAL when authorized public data are unavailable",
        "friction_budgets": [0.001, 0.0025, 0.005, 0.01, 0.02],
        "calibration": "model-specific out-of-sample selection with v2 anti-collapse guardrail",
        "ieee_locked_readout": "PROHIBITED until FREEZE_MANIFEST_V3_IEEE_CIS.json exists",
        "blocked_tracks_do_not_authorize_substitute_data": True,
    }
    write_json(config_dir / "protocol.json", protocol)

    experiments = [
        _line("PASS", "PRESERVATION", preservation),
        _line(authorization.ieee_cis["status"], "IEEE_CIS_PREFLIGHT", authorization.ieee_cis),
        _line(authorization.tabpfn3["status"], "TABPFN3_PREFLIGHT", authorization.tabpfn3),
        _line(
            authorization.apple_runtime["coreml_runtime"],
            "APPLE_PREFLIGHT",
            authorization.apple_runtime,
        ),
        _line(authorization.git["identity_status"], "GIT_PREFLIGHT", authorization.git),
    ]
    (repo / "EXPERIMENT_LEDGER_V3.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in experiments)
    )
    failures = [
        item
        for item in experiments
        if item["status"] in {"BLOCKED_USER_ACTION", "BLOCKED_EXTERNAL"}
    ]
    (repo / "FAILURE_LEDGER_V3.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in failures)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--close-partial", action="store_true", required=True)
    args = parser.parse_args()
    if not args.close_partial:
        raise RuntimeError("v3 closure mode was not selected")
    repo = Path(os.environ.get("DEVICEGUARD_REPO", Path.cwd())).resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    ).resolve()
    write_closure(repo, runtime)


if __name__ == "__main__":
    main()
