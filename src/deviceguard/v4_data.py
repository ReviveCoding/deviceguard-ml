"""Memory-aware IEEE-CIS ingestion and protocol freeze for DeviceGuard v4."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl

from .config import Paths
from .governance import sha256_file, utc_now, write_json

PROTOCOL_ID = "deviceguard-v4-authorized-external-20260907"
RAW_EXPECTATIONS: dict[str, dict[str, str | int | None]] = {
    "ieee-fraud-detection.zip": {
        "sha256": "4cc646da09d0a9b265983ffed775b1f9ee15af5266586df610e04d6adae0b829",
        "rows": None,
    },
    "train_transaction.csv": {
        "sha256": "3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642",
        "rows": 590_540,
    },
    "train_identity.csv": {
        "sha256": "b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c",
        "rows": 144_233,
    },
}
ROLE_NAMES = (
    "FIT",
    "VALIDATION",
    "CALIBRATION",
    "POLICY",
    "CANDIDATE_SELECTION",
    "LOCKED_FUTURE",
)
ROLE_FRACTIONS = (0.50, 0.62, 0.72, 0.82, 0.91)
FRICTION_BUDGETS = (0.001, 0.0025, 0.005, 0.01, 0.02)

# Publicly named transaction fields with plausible transaction-time availability.
# Anonymous C/D/M/V fields and identity fields are intentionally FULL-only.
IEEE_EDGE_CANDIDATES = [
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
]
IEEE_MIN_CANDIDATES = ["TransactionAmt", "ProductCD", "card4", "card6"]


def _csv_rows(path: Path) -> int:
    with path.open("rb", buffering=1024 * 1024) as handle:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: handle.read(8 << 20), b"")) - 1


def qualify_raw(raw_root: Path) -> dict[str, Any]:
    """Independently hash/count the authorized local files and reject drift."""
    records: dict[str, Any] = {}
    for name, expected in RAW_EXPECTATIONS.items():
        path = raw_root / name
        if not path.is_file():
            raise RuntimeError(f"required authorized local input is absent: {name}")
        actual_hash = sha256_file(path)
        rows = _csv_rows(path) if expected["rows"] is not None else None
        if actual_hash != expected["sha256"] or rows != expected["rows"]:
            raise RuntimeError(
                f"IEEE protocol stopped: qualified value mismatch for {name}; "
                f"sha256={actual_hash}, rows={rows}"
            )
        records[name] = {
            "size_bytes": path.stat().st_size,
            "sha256": actual_hash,
            "row_count_excluding_header": rows,
            "qualified": True,
        }
    for name in ("test_transaction.csv", "test_identity.csv", "sample_submission.csv"):
        path = raw_root / name
        if path.is_file():
            records[name] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "row_count_excluding_header": _csv_rows(path),
                "qualified": True,
                "scientific_role": "UNLABELED_NOT_USED_FOR_SCIENTIFIC_EVALUATION",
            }
    return records


def qualify_kaggle(paths: Paths | None = None) -> dict[str, Any]:
    """Verify official CLI access without locating or reading credentials."""
    runtime = (paths if paths is not None else Paths.from_environment()).runtime
    kaggle = runtime / "envs/kaggle-cli/bin/kaggle"
    if not kaggle.is_file():
        raise RuntimeError(f"authoritative Kaggle CLI absent: {kaggle}")
    version = subprocess.check_output([str(kaggle), "--version"], text=True).strip()
    probe = subprocess.run(
        [
            str(kaggle),
            "competitions",
            "files",
            "ieee-fraud-detection",
            "--page-size",
            "5",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        raise RuntimeError("Kaggle authorization probe failed; credentials were not inspected")
    return {
        "status": "PASS",
        "ieee_cis_access": "PASS",
        "cli_version": version.removeprefix("Kaggle CLI "),
        "probe": "competitions files ieee-fraud-detection --page-size 5",
        "credential_backend": "OFFICIAL_CLI_UNINSPECTED",
        "secrets_recorded": False,
    }


def _schema(frame: pl.LazyFrame) -> dict[str, str]:
    return {name: str(dtype) for name, dtype in frame.collect_schema().items()}


def _schema_fingerprint(schema: dict[str, str]) -> str:
    encoded = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _scan_csv(path: Path) -> pl.LazyFrame:
    return pl.scan_csv(
        path,
        infer_schema_length=20_000,
        null_values=["", "nan", "NaN", "null", "NULL"],
        empty_string_is_null=True,
    )


def _stage_one(source: Path, staged: Path, validated: Path) -> dict[str, Any]:
    staged.parent.mkdir(parents=True, exist_ok=True)
    validated.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scan = _scan_csv(source)
    schema = _schema(scan)
    if not staged.exists():
        scan.sink_parquet(
            staged,
            compression="zstd",
            compression_level=3,
            row_group_size=100_000,
            engine="streaming",
        )
    if validated.exists() or validated.is_symlink():
        if validated.stat().st_ino != staged.stat().st_ino:
            raise RuntimeError(f"validated path is not the qualified staged inode: {validated}")
    else:
        os.link(staged, validated)
    parquet = pl.scan_parquet(validated)
    count = int(parquet.select(pl.len()).collect(engine="streaming").item())
    actual_schema = _schema(parquet)
    if actual_schema != schema:
        raise RuntimeError(f"Parquet schema drift for {source.name}")
    return {
        "source": str(source),
        "staged_parquet": str(staged),
        "validated_parquet": str(validated),
        "parquet_sha256": sha256_file(validated),
        "row_count": count,
        "schema": schema,
        "schema_fingerprint": _schema_fingerprint(schema),
        "conversion_seconds": time.perf_counter() - started,
        "process_peak_rss_kib_before": before,
        "process_peak_rss_kib_after": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "duplicate_storage_avoided_with_hardlink": staged.stat().st_ino == validated.stat().st_ino,
    }


def _role_boundaries(transaction_dt: np.ndarray) -> list[int]:
    ordered = np.sort(np.asarray(transaction_dt, dtype=np.int64), kind="stable")
    boundaries: list[int] = []
    for fraction in ROLE_FRACTIONS:
        raw_index = min(len(ordered) - 1, max(0, int(fraction * len(ordered)) - 1))
        boundary = int(ordered[raw_index])
        if boundaries and boundary <= boundaries[-1]:
            boundary = boundaries[-1] + 1
        boundaries.append(boundary)
    return boundaries


def assign_roles(transaction_dt: np.ndarray, boundaries: list[int]) -> np.ndarray:
    """Assign strictly chronological roles using outcome-independent boundaries."""
    return np.asarray(ROLE_NAMES, dtype=object)[
        np.searchsorted(np.asarray(boundaries), np.asarray(transaction_dt), side="left")
    ].astype(str)


def _column_profile(frame: pl.LazyFrame, schema: dict[str, str]) -> list[dict[str, Any]]:
    names = list(schema)
    expressions: list[pl.Expr] = []
    for name in names:
        expressions.extend(
            [
                pl.col(name).null_count().alias(f"null::{name}"),
                pl.col(name).n_unique().alias(f"unique::{name}"),
            ]
        )
    result = frame.select(expressions).collect(engine="streaming").row(0, named=True)
    return [
        {
            "column": name,
            "dtype": schema[name],
            "missing_count": int(result[f"null::{name}"]),
            "cardinality_including_null": int(result[f"unique::{name}"]),
        }
        for name in names
    ]


def _family(name: str, dtype: str) -> str:
    if name.startswith("V") and name[1:].isdigit():
        return "anonymous_V"
    if name.startswith("C") and name[1:].isdigit():
        return "anonymous_C"
    if name.startswith("D") and name[1:].isdigit():
        return "anonymous_D"
    if name.startswith("M") and name[1:].isdigit():
        return "anonymous_M"
    if name.startswith("id_"):
        return "identity"
    if name in {"DeviceType", "DeviceInfo"}:
        return "device_identity"
    if dtype in {"String", "Categorical", "Enum"}:
        return "categorical"
    return "numeric"


def build_data_qa_and_freeze_a(paths: Paths) -> dict[str, Any]:
    """Qualify, stage, profile, split, and freeze the outcome-independent protocol."""
    paths.ensure()
    raw_root = paths.data / "raw/ieee-cis"
    authorization = qualify_kaggle(paths)
    raw_files = qualify_raw(raw_root)
    staged_root = paths.data / "staged/v4"
    validated_root = paths.data / "validated/v4"
    tx_record = _stage_one(
        raw_root / "train_transaction.csv",
        staged_root / "train_transaction.parquet",
        validated_root / "train_transaction.parquet",
    )
    id_record = _stage_one(
        raw_root / "train_identity.csv",
        staged_root / "train_identity.parquet",
        validated_root / "train_identity.parquet",
    )
    tx = pl.scan_parquet(validated_root / "train_transaction.parquet")
    ident = pl.scan_parquet(validated_root / "train_identity.parquet")
    tx_schema = cast(dict[str, str], tx_record["schema"])
    id_schema = cast(dict[str, str], id_record["schema"])
    required = {"TransactionID", "TransactionDT", "isFraud"}
    if missing := required - tx_schema.keys():
        raise RuntimeError(f"transaction schema missing {sorted(missing)}")
    if "TransactionID" not in id_schema:
        raise RuntimeError("identity schema missing TransactionID")

    core = tx.select("TransactionID", "TransactionDT", "isFraud").collect(engine="streaming")
    id_keys = ident.select("TransactionID").collect(engine="streaming")
    if core["TransactionID"].n_unique() != core.height:
        raise RuntimeError("TransactionID is not unique in train_transaction")
    if id_keys["TransactionID"].n_unique() != id_keys.height:
        raise RuntimeError("TransactionID is not unique in train_identity")
    labels = core["isFraud"].to_numpy()
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise RuntimeError("isFraud domain is not exactly {0,1}")

    transaction_dt = core["TransactionDT"].to_numpy()
    boundaries = _role_boundaries(transaction_dt)
    roles = assign_roles(transaction_dt, boundaries)
    role_path = validated_root / "ieee_cis_roles.parquet"
    pl.DataFrame(
        {
            "TransactionID": core["TransactionID"],
            "TransactionDT": core["TransactionDT"],
            "role": roles,
        }
    ).write_parquet(role_path, compression="zstd")

    tx_profile = _column_profile(tx, tx_schema)
    id_profile = _column_profile(ident, id_schema)
    id_set = set(id_keys["TransactionID"].to_list())
    join_rows = sum(value in id_set for value in core["TransactionID"].to_list())
    role_summary: dict[str, Any] = {}
    for role in ROLE_NAMES:
        mask = roles == role
        role_summary[role] = {
            "row_count": int(mask.sum()),
            "transaction_dt_min": int(transaction_dt[mask].min()),
            "transaction_dt_max": int(transaction_dt[mask].max()),
            "fraud_prevalence": float(labels[mask].mean()),
        }
    ordered_roles = [role_summary[name] for name in ROLE_NAMES]
    if any(
        left["transaction_dt_max"] >= right["transaction_dt_min"]
        for left, right in itertools.pairwise(ordered_roles)
    ):
        raise RuntimeError("temporal role TransactionDT ranges overlap")

    all_features = [
        name
        for name in list(tx_schema) + [x for x in id_schema if x != "TransactionID"]
        if name not in {"TransactionID", "TransactionDT", "isFraud"}
    ]
    edge = [name for name in IEEE_EDGE_CANDIDATES if name in tx_schema]
    minimum = [name for name in IEEE_MIN_CANDIDATES if name in tx_schema]
    family_counts: dict[str, int] = {}
    for name in all_features:
        dtype = tx_schema.get(name, id_schema.get(name, "unknown"))
        family = _family(name, dtype)
        family_counts[family] = family_counts.get(family, 0) + 1

    duplicate_tx = core.height - core.n_unique()
    duplicate_id = id_keys.height - id_keys.n_unique()
    qa = {
        "protocol_id": PROTOCOL_ID,
        "created_at": utc_now(),
        "transaction_rows": core.height,
        "identity_rows": id_keys.height,
        "transaction_id_unique": True,
        "identity_transaction_id_unique": True,
        "duplicate_core_transaction_rows": duplicate_tx,
        "duplicate_identity_key_rows": duplicate_id,
        "identity_join_rows": join_rows,
        "identity_join_fraction": join_rows / core.height,
        "transaction_dt_min": int(transaction_dt.min()),
        "transaction_dt_max": int(transaction_dt.max()),
        "is_fraud_domain": [0, 1],
        "fraud_prevalence": float(labels.mean()),
        "role_summary": role_summary,
        "feature_family_counts": family_counts,
        "device_identity_feature_availability": {
            name: name in id_schema for name in ("DeviceType", "DeviceInfo")
        },
        "transaction_columns": tx_profile,
        "identity_columns": id_profile,
        "invalid_values": {
            "non_finite_numeric": "CSV NaN spellings parsed as null; Parquet schema validated",
            "label_out_of_domain": 0,
            "negative_transaction_dt": int((transaction_dt < 0).sum()),
        },
    }
    artifact_dir = paths.repo / "artifacts/v4"
    report_dir = paths.repo / "reports/v4"
    config_dir = paths.repo / "configs/v4"
    evidence_dir = paths.repo / "evidence/v4"
    for directory in (artifact_dir, report_dir, config_dir, evidence_dir):
        directory.mkdir(parents=True, exist_ok=True)
    write_json(artifact_dir / "IEEE_CIS_DATA_QA.json", qa)
    source_manifest = {
        "protocol_id": PROTOCOL_ID,
        "source": "Kaggle IEEE-CIS Fraud Detection public competition benchmark",
        "competition_name": "ieee-fraud-detection",
        "accessed_at": utc_now(),
        "authorization": authorization,
        "files": raw_files,
        "staging": {"train_transaction": tx_record, "train_identity": id_record},
        "license_boundary": (
            "Use is governed by Kaggle competition rules; this is public benchmark data, "
            "not Apple, Wallet, production, or prospective deployment evidence."
        ),
        "raw_data_committed": False,
    }
    write_json(artifact_dir / "IEEE_CIS_SOURCE_MANIFEST.json", source_manifest)

    freeze = {
        "freeze": "A_DATA_PROTOCOL",
        "protocol_id": PROTOCOL_ID,
        "frozen_at": utc_now(),
        "source_manifest_sha256": sha256_file(artifact_dir / "IEEE_CIS_SOURCE_MANIFEST.json"),
        "qa_sha256": sha256_file(artifact_dir / "IEEE_CIS_DATA_QA.json"),
        "raw_hashes": {name: row["sha256"] for name, row in raw_files.items()},
        "role_index": str(role_path),
        "role_index_sha256": sha256_file(role_path),
        "role_boundaries": dict(zip(ROLE_NAMES[:-1], boundaries, strict=True)),
        "roles": role_summary,
        "feature_contracts": {"IEEE_FULL": all_features, "IEEE_EDGE": edge, "IEEE_MIN": minimum},
        "feature_semantics": {
            "IEEE_FULL": "all benchmark predictors after identifier/label/time exclusion",
            "IEEE_EDGE": (
                "publicly named transaction attributes with plausible transaction-time semantics"
            ),
            "IEEE_MIN": "compact interpretable subset",
            "anonymous_boundary": "C/D/M/V and id_* are FULL-only; no physical-signal claim",
        },
        "fit_safety": (
            "all imputers, category maps, encoders, scalers, and aggregates fit on FIT only"
        ),
        "allowed_models": [
            "R0_RULES",
            "B1_LOGISTIC",
            "B2_XGBOOST_CUDA",
            "B3_CATBOOST_GPU",
            "M6_TABM",
            "M7_TABM_MINI",
            "M8_FT_TRANSFORMER",
            "TABPFN_FOUNDATION",
        ],
        "trial_budgets": {
            "xgboost": 20,
            "catboost": 12,
            "tabm": 12,
            "tabm_mini": 10,
            "ft_transformer": 8,
        },
        "calibrators": ["none", "platt", "isotonic", "beta", "temperature_neural"],
        "calibrator_selection": (
            "chronological OOS within CALIBRATION; score-resolution and >=80% budget-use gate"
        ),
        "friction_budgets": list(FRICTION_BUDGETS),
        "primary_friction": 0.01,
        "metrics": {
            "primary": [
                "average_precision",
                "fraud_capture_at_1pct_legitimate_friction",
                "recall_at_1pct_fpr",
            ],
            "secondary": [
                "roc_auc",
                "brier",
                "ece",
                "observed_friction",
                "precision_at_capacity",
                "temporal_slices",
            ],
        },
        "statistics": {
            "method": "paired TransactionDT-respecting contiguous-block bootstrap",
            "block_count": 24,
            "replicates": 1000,
            "interval": 0.95,
            "anchor": "B2_XGBOOST_CUDA_IEEE_FULL",
            "superiority_rule": "two-sided 95% interval excludes zero in favorable direction",
        },
        "tabpfn_protocol": (
            "inspect installed official version limits; freeze a development-selected supported "
            "EDGE/subset/sample without ignore_pretraining_limits before outcome evaluation"
        ),
        "locked_future": "NO_MODEL_PREDICTIONS_OR_METRICS_BEFORE_FREEZE_B",
    }
    freeze_path = paths.repo / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json"
    write_json(freeze_path, freeze)
    return freeze


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-and-freeze-a", action="store_true", required=True)
    parser.parse_args()
    os.environ.setdefault("DEVICEGUARD_REPO", str(Path.cwd()))
    freeze = build_data_qa_and_freeze_a(Paths.from_environment())
    print(json.dumps({"protocol_id": freeze["protocol_id"], "freeze": freeze["freeze"]}))


if __name__ == "__main__":
    main()
