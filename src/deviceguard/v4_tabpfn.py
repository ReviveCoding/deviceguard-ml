"""Frozen isolated-environment handoff and actual-state TabPFN v4 result."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .config import Paths
from .governance import sha256_file, sha256_json, utc_now, write_json
from .v4_data import PROTOCOL_ID, ROLE_NAMES

TABPFN_ENV = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/tabpfn-v4")


def _environment_fingerprint() -> dict[str, Any]:
    python = TABPFN_ENV / "bin/python"
    freeze = subprocess.check_output([str(python), "-m", "pip", "freeze"], text=True)
    packages = sorted(line for line in freeze.splitlines() if line)
    encoded = ("\n".join(packages) + "\n").encode()
    return {
        "environment": str(TABPFN_ENV),
        "python_version": subprocess.check_output(
            [str(python), "--version"], text=True, stderr=subprocess.STDOUT
        ).strip(),
        "package_version": next(
            line.split("==", 1)[1] for line in packages if line.lower().startswith("tabpfn==")
        ),
        "packages": packages,
        "pip_freeze_sha256": hashlib.sha256(encoded).hexdigest(),
        "isolated_from_deviceguard_environment": True,
    }


def create_blocked_handoff(paths: Paths) -> dict[str, Any]:
    """Freeze supported inputs and preserve the official license-acceptance blocker."""
    freeze_a_path = paths.repo / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json"
    freeze_b_path = paths.repo / "FREEZE_MANIFEST_V4_IEEE_FINAL.json"
    if not freeze_a_path.is_file() or not freeze_b_path.is_file():
        raise RuntimeError("IEEE Freeze A and Freeze B are required before TabPFN handoff")
    freeze_a = json.loads(freeze_a_path.read_text())
    encoder_path = paths.data / "curated/v4/encoder.json"
    encoder = json.loads(encoder_path.read_text())
    full = np.load(paths.data / "curated/v4/ieee_full_float32.npy", mmap_mode="r")
    labels = np.load(paths.data / "curated/v4/labels.npy")
    roles = pl.read_parquet(paths.data / "validated/v4/ieee_cis_roles.parquet")["role"].to_numpy()
    columns = encoder["contract_indices"]["IEEE_EDGE"]
    handoff_root = paths.data / "curated/v4/tabpfn_handoff"
    handoff_root.mkdir(parents=True, exist_ok=True)
    inputs: dict[str, Any] = {}
    for role in ROLE_NAMES:
        indices = np.flatnonzero(roles == role)
        matrix = np.ascontiguousarray(full[indices][:, columns], dtype=np.float32)
        path = handoff_root / f"{role}.npz"
        if role == "LOCKED_FUTURE":
            np.savez_compressed(path, x=matrix, source_row_index=indices)
            contains_labels = False
        else:
            np.savez_compressed(path, x=matrix, y=labels[indices], source_row_index=indices)
            contains_labels = True
        inputs[role] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "rows": len(indices),
            "features": len(columns),
            "contains_labels": contains_labels,
        }

    environment = _environment_fingerprint()
    feature_names = freeze_a["feature_contracts"]["IEEE_EDGE"]
    feature_contract_hash = sha256_json(feature_names)
    freeze = {
        "freeze": "TABPFN_ISOLATED_HANDOFF_PRE_OUTCOME",
        "protocol_id": f"{PROTOCOL_ID}-tabpfn-r1",
        "frozen_at": utc_now(),
        "parent_ieee_freeze_b_sha256": sha256_file(freeze_b_path),
        "input_contract": "IEEE_EDGE",
        "input_feature_names": feature_names,
        "feature_contract_sha256": feature_contract_hash,
        "inputs": inputs,
        "installed_documentation_limits": {
            "default_model": "TabPFN-3",
            "documented_envelopes_rows_by_features": [
                [1_000_000, 200],
                [100_000, 2_000],
                [1_000, 20_000],
            ],
            "ieee_full_features": len(freeze_a["feature_contracts"]["IEEE_FULL"]),
            "ieee_edge_features": len(feature_names),
            "choice": (
                "IEEE_EDGE because 295k-row IEEE_FULL is outside the documented wide-data "
                "envelope; EDGE is within the 1M-by-200 envelope"
            ),
        },
        "configuration": {
            "n_estimators": 1,
            "device": "cuda",
            "fit_mode": "low_memory",
            "memory_saving_mode": "auto",
            "ignore_pretraining_limits": False,
            "random_state": 20260907,
        },
        "environment": environment,
        "checkpoint": "tabpfn-v3-classifier-v3_default.ckpt",
        "checkpoint_sha256": None,
        "authorization": {
            "official_api_token_valid": True,
            "weight_license_accepted": False,
            "checkpoint_access": "FAIL",
            "credential_value_recorded": False,
        },
        "licenses": {
            "code": "Prior Labs License (Apache 2.0 with additional attribution)",
            "tabpfn_3_weights": "NON_COMMERCIAL",
            "commercial_deployability": "NOT_ESTABLISHED",
        },
        "locked_prediction": (
            "PROHIBITED until official weight-license acceptance succeeds and a successor "
            "pre-outcome freeze binds the downloaded checkpoint hash"
        ),
    }
    freeze_path = paths.repo / "FREEZE_MANIFEST_V4_TABPFN.json"
    write_json(freeze_path, freeze)
    result = {
        "protocol_id": freeze["protocol_id"],
        "status": "BLOCKED_EXTERNAL_LICENSE_ACCEPTANCE",
        "evaluated": False,
        "authorization": freeze["authorization"],
        "package_version": environment["package_version"],
        "checkpoint": freeze["checkpoint"],
        "checkpoint_downloaded": False,
        "metrics": None,
        "prediction_artifact": None,
        "foundation_model_conclusion": (
            "NOT_EVALUATED: valid API token, but official TabPFN-3 weight license is not "
            "accepted; no checkpoint or prediction was obtained"
        ),
        "cpu_or_limit_override_used": False,
        "freeze_sha256": sha256_file(freeze_path),
    }
    write_json(paths.repo / "artifacts/v4/TABPFN_RESULT.json", result)
    write_json(paths.repo / "artifacts/v4/TABPFN_ENVIRONMENT.json", environment)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-blocked-handoff", action="store_true", required=True)
    parser.parse_args()
    os.environ.setdefault("DEVICEGUARD_REPO", str(Path.cwd()))
    result = create_blocked_handoff(Paths.from_environment())
    print(json.dumps({"status": result["status"], "evaluated": result["evaluated"]}))


if __name__ == "__main__":
    main()
