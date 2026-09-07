"""Resumable authorized IEEE-CIS v2 external-protocol preparation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Paths
from .governance import sha256_file, utc_now, write_json

IEEE_EDGE_FEATURES = [
    "TransactionAmt",
    "ProductCD",
    "card4",
    "card6",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
]
IEEE_MIN_FEATURES = ["TransactionAmt", "ProductCD", "card4", "card6"]


def assign_ieee_roles(transaction_dt: np.ndarray) -> np.ndarray:
    """Assign chronological roles from ordering alone, before any result readout."""
    values = np.asarray(transaction_dt)
    order = np.argsort(values, kind="stable")
    fractions = (0.50, 0.62, 0.72, 0.82, 0.91, 1.0)
    names = (
        "FIT",
        "VALIDATION",
        "CALIBRATION",
        "POLICY",
        "CANDIDATE_SELECTION",
        "LOCKED_FUTURE",
    )
    roles = np.empty(len(values), dtype=object)
    start = 0
    for fraction, name in zip(fractions, names, strict=True):
        stop = min(len(values), int(fraction * len(values)))
        roles[order[start:stop]] = name
        start = stop
    return roles.astype(str)


def prepare_external(paths: Paths) -> None:
    credential = Path.home() / ".kaggle/kaggle.json"
    if not credential.exists():
        raise RuntimeError(
            "BLOCKED_USER_ACTION: configure Kaggle credentials and accept "
            "IEEE-CIS competition rules"
        )
    raw = paths.data / "raw/ieee-cis"
    transaction = raw / "train_transaction.csv"
    identity = raw / "train_identity.csv"
    if not transaction.exists() or not identity.exists():
        raise RuntimeError(
            "Authorized files absent; run `kaggle competitions download "
            "-c ieee-fraud-detection`, then extract them"
        )
    # Read only schema and ordering fields before the external freeze protocol is authored.
    transaction_header = pd.read_csv(transaction, nrows=0).columns.tolist()
    identity_header = pd.read_csv(identity, nrows=0).columns.tolist()
    required = {"TransactionID", "TransactionDT", "isFraud"}
    if not required.issubset(transaction_header):
        raise RuntimeError(
            f"IEEE transaction schema missing {sorted(required - set(transaction_header))}"
        )
    ordering = pd.read_csv(transaction, usecols=["TransactionID", "TransactionDT"])
    roles = assign_ieee_roles(ordering["TransactionDT"].to_numpy())
    role_frame = ordering.assign(role=roles)
    staged = paths.data / "staged/v2"
    staged.mkdir(parents=True, exist_ok=True)
    roles_path = staged / "ieee_cis_roles.parquet"
    role_frame.to_parquet(roles_path, index=False)
    full_features = [
        column
        for column in transaction_header + identity_header
        if column not in {"TransactionID", "TransactionDT", "isFraud"}
    ]
    freeze = {
        "protocol_id": "deviceguard-v2-ieee-cis-external-20260907",
        "frozen_at": utc_now(),
        "source": "Kaggle IEEE-CIS Fraud Detection competition; authorized local files",
        "access_boundary": "credential and competition-rule acceptance required",
        "files": {
            "train_transaction.csv": {
                "sha256": sha256_file(transaction),
                "size_bytes": transaction.stat().st_size,
            },
            "train_identity.csv": {
                "sha256": sha256_file(identity),
                "size_bytes": identity.stat().st_size,
            },
        },
        "roles_sha256": sha256_file(roles_path),
        "role_counts": pd.Series(roles).value_counts().to_dict(),
        "feature_contracts": {
            "IEEE_FULL": full_features,
            "IEEE_EDGE": [x for x in IEEE_EDGE_FEATURES if x in transaction_header],
            "IEEE_MIN": [x for x in IEEE_MIN_FEATURES if x in transaction_header],
        },
        "anonymous_semantics": "Vxxx/Cxx/Dxx remain FULL-only unless separately justified",
        "locked_readout": "PROHIBITED until models, calibrators, and thresholds are frozen",
    }
    write_json(paths.repo / "FREEZE_MANIFEST_V2_EXTERNAL.json", freeze)
    print(json.dumps(freeze, indent=2))
    raise RuntimeError(
        "External data protocol frozen. Run the versioned external benchmark "
        "implementation after review; locked labels were not read."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-and-run", action="store_true", required=True)
    parser.parse_args()
    os.environ.setdefault("DEVICEGUARD_REPO", str(Path.cwd()))
    prepare_external(Paths.from_environment())


if __name__ == "__main__":
    main()
