"""Authorized IEEE-CIS v3 data-QA and pre-readout freeze gate."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl

from .config import Paths
from .governance import sha256_file, utc_now, write_json
from .v2_external import IEEE_EDGE_FEATURES, IEEE_MIN_FEATURES, assign_ieee_roles
from .v3_closure import PROTOCOL_ID


def _schema(scan: pl.LazyFrame) -> dict[str, str]:
    return {name: str(dtype) for name, dtype in scan.collect_schema().items()}


def _null_counts(scan: pl.LazyFrame, columns: list[str]) -> dict[str, int]:
    row = scan.select([pl.col(name).null_count().alias(name) for name in columns]).collect(
        engine="streaming"
    )
    return {name: int(row[name][0]) for name in columns}


def freeze_authorized_ieee(paths: Paths) -> dict[str, Any]:
    """QA authorized local inputs and freeze choices without reading future metrics."""
    credential = Path.home() / ".kaggle/kaggle.json"
    if not credential.is_file() and not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError(
            "BLOCKED_USER_ACTION: configure official Kaggle credentials and accept IEEE-CIS rules"
        )
    raw = paths.data / "raw/ieee-cis"
    transaction = raw / "train_transaction.csv"
    identity = raw / "train_identity.csv"
    if not transaction.is_file() or not identity.is_file():
        raise RuntimeError("authorized IEEE-CIS train_transaction/train_identity files are absent")

    tx = pl.scan_csv(transaction, infer_schema_length=10_000)
    ident = pl.scan_csv(identity, infer_schema_length=10_000)
    tx_schema = _schema(tx)
    ident_schema = _schema(ident)
    required = {"TransactionID", "TransactionDT", "isFraud"}
    if missing := required - set(tx_schema):
        raise RuntimeError(f"transaction schema missing {sorted(missing)}")
    if "TransactionID" not in ident_schema:
        raise RuntimeError("identity schema missing TransactionID")

    tx_core = tx.select("TransactionID", "TransactionDT", "isFraud").collect(engine="streaming")
    id_keys = ident.select("TransactionID").collect(engine="streaming")
    if tx_core["TransactionID"].n_unique() != tx_core.height:
        raise RuntimeError("TransactionID is not unique in train_transaction")
    if id_keys["TransactionID"].n_unique() != id_keys.height:
        raise RuntimeError("TransactionID is not unique in train_identity")
    roles = assign_ieee_roles(tx_core["TransactionDT"].to_numpy())
    staged = paths.data / "staged/v3"
    staged.mkdir(parents=True, exist_ok=True)
    roles_path = staged / "ieee_cis_roles.parquet"
    tx_core.select("TransactionID", "TransactionDT").with_columns(
        pl.Series("role", roles)
    ).write_parquet(roles_path)

    tx_columns = list(tx_schema)
    id_columns = [name for name in ident_schema if name != "TransactionID"]
    full = [
        name
        for name in tx_columns + id_columns
        if name not in {"TransactionID", "TransactionDT", "isFraud"}
    ]
    identity_set = set(id_keys["TransactionID"].to_list())
    join_count = int(sum(value in identity_set for value in tx_core["TransactionID"].to_list()))
    role_values, role_counts = np.unique(roles, return_counts=True)
    qa = {
        "transaction_rows": tx_core.height,
        "identity_rows": id_keys.height,
        "transaction_id_unique": True,
        "identity_transaction_id_unique": True,
        "identity_join_rows": join_count,
        "identity_join_fraction": join_count / tx_core.height,
        "fraud_prevalence": float(cast(float, tx_core["isFraud"].mean())),
        "transaction_dt_min": int(cast(int, tx_core["TransactionDT"].min())),
        "transaction_dt_max": int(cast(int, tx_core["TransactionDT"].max())),
        "transaction_schema": tx_schema,
        "identity_schema": ident_schema,
        "transaction_missing_counts": _null_counts(tx, tx_columns),
        "identity_missing_counts": _null_counts(ident, list(ident_schema)),
    }
    write_json(paths.repo / "artifacts/v3/IEEE_CIS_DATA_QA.json", qa)
    freeze = {
        "protocol_id": f"{PROTOCOL_ID}-ieee-r1",
        "frozen_at": utc_now(),
        "source": "Kaggle IEEE-CIS Fraud Detection competition; authorized local files",
        "competition_access_boundary": "official Kaggle authentication and accepted rules",
        "files": {
            transaction.name: {
                "size_bytes": transaction.stat().st_size,
                "sha256": sha256_file(transaction),
            },
            identity.name: {"size_bytes": identity.stat().st_size, "sha256": sha256_file(identity)},
        },
        "roles_path": str(roles_path),
        "roles_sha256": sha256_file(roles_path),
        "role_counts": dict(zip(role_values.tolist(), role_counts.tolist(), strict=True)),
        "feature_contracts": {
            "IEEE_FULL": full,
            "IEEE_EDGE": [name for name in IEEE_EDGE_FEATURES if name in tx_schema],
            "IEEE_MIN": [name for name in IEEE_MIN_FEATURES if name in tx_schema],
        },
        "anonymous_feature_boundary": "Vxxx/Cxx/Dxx are FULL-only; no device-local claim",
        "model_families": [
            "logistic",
            "xgboost_cuda",
            "catboost_gpu",
            "tabm",
            "tabm_mini",
            "ft_transformer",
        ],
        "trial_budgets": {
            "xgboost": 20,
            "catboost": 12,
            "tabm": 12,
            "tabm_mini": 10,
            "ft_transformer": 8,
        },
        "calibration": (
            "per-model OOS selection; none/Platt/isotonic/beta/temperature where applicable"
        ),
        "policy_friction_budgets": [0.001, 0.0025, 0.005, 0.01, 0.02],
        "policy_guardrail": "v2 anti-collapse score-resolution and budget-utilization gate",
        "statistics": (
            "paired TransactionDT-respecting block bootstrap, 95% intervals versus XGBoost"
        ),
        "headline_hypothesis": (
            "advanced model improves AP or matched 1% capture versus XGBoost under frozen gates"
        ),
        "locked_readout": (
            "PROHIBITED until trained model/calibrator/threshold bundles are added to a "
            "reviewed successor freeze"
        ),
    }
    freeze_path = paths.repo / "FREEZE_MANIFEST_V3_IEEE_CIS.json"
    write_json(freeze_path, freeze)
    return freeze


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", required=True)
    parser.parse_args()
    os.environ.setdefault("DEVICEGUARD_REPO", str(Path.cwd()))
    freeze_authorized_ieee(Paths.from_environment())
    print("IEEE-CIS v3 data QA and pre-readout freeze passed; review freeze before modeling")


if __name__ == "__main__":
    main()
