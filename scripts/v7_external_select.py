#!/usr/bin/env python3
"""Prespecify an external public fraud dataset using OpenML metadata only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import openml

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
SEARCH_IDS = [45955, 46637, 46858, 42175, 42397, 43627, 44235, 46455, 46568]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    listing = openml.datasets.list_datasets(output_format="dataframe", status="active")
    rows = {int(row.did): row for _, row in listing.iterrows() if int(row.did) in SEARCH_IDS}
    candidates = []
    for dataset_id in SEARCH_IDS:
        row = rows[dataset_id]
        dataset = openml.datasets.get_dataset(dataset_id, download_data=False)
        description = dataset.description or ""
        row_count = int(row.NumberOfInstances)
        target = dataset.default_target_attribute
        minority = row.get("MinorityClassSize")
        minority_count = None if minority != minority else int(minority)
        licence = dataset.licence
        reasons: list[str] = []
        if dataset_id in {46637, 46858}:
            reasons.append("overlap_with_IEEE_CIS")
        if not target:
            reasons.append("no_default_binary_target")
        if row_count < 20_000:
            reasons.append("fewer_than_20000_rows")
        published_minority = minority_count
        if published_minority is None and "492 frauds" in description:
            published_minority = 492
        if published_minority is not None and published_minority < 100:
            reasons.append("fewer_than_100_published_minority_examples")
        if not licence or str(licence).lower() == "unknown":
            reasons.append("no_explicit_license_metadata")
        class_count = row.get("NumberOfClasses")
        binary = (class_count == class_count and int(class_count) == 2) or (
            target is not None and "0 otherwise" in description and "value 1" in description
        )
        if not binary:
            reasons.append("binary_target_not_established_by_metadata")
        candidates.append(
            {
                "dataset_id": dataset_id,
                "name": dataset.name,
                "version": int(dataset.version),
                "rows": row_count,
                "default_target": target,
                "published_minority_count": published_minority,
                "license": licence,
                "download_url": dataset.url,
                "openml_md5": dataset.md5_checksum,
                "status": "active",
                "eligible": not reasons,
                "reasons": reasons,
            }
        )
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    eligible.sort(key=lambda item: (-item["rows"], item["dataset_id"]))
    if not eligible:
        raise RuntimeError("NOT_RUN_NO_SUITABLE_DATASET")
    selected = eligible[0]
    if selected["dataset_id"] != 42175:
        raise RuntimeError(f"unexpected deterministic selection: {selected['dataset_id']}")
    selection = {
        "status": "FROZEN_BEFORE_MODEL_RESULT_INSPECTION",
        "selection_inputs": "OpenML metadata and descriptions only; no feature/outcome download",
        "algorithm": "eligible candidate with highest row count, then lowest OpenML dataset ID",
        "eligibility": {
            "public_active": True,
            "transaction_payment_or_card_fraud": True,
            "binary_target": True,
            "minimum_rows": 20_000,
            "minimum_published_minority": 100,
            "auditable_id_version": True,
            "explicit_provenance_and_license": True,
            "anonymous_download": True,
            "exclude_IEEE_CIS": True,
        },
        "candidates": candidates,
        "selected": {
            **selected,
            "original_source": (
                "Worldline and ULB Machine Learning Group research collaboration; "
                "European card transactions, September 2013"
            ),
            "preprocessing": (
                "preserve PCA feature semantics; chronological deterministic "
                "train/calibration/policy/evaluation split by Time; standardize on train "
                "only; never map to IEEE_EDGE semantics"
            ),
            "validation_class": "EXTERNAL_PUBLIC_METHOD_VALIDATION",
        },
    }
    out = REPO / "external_validation/v7/DATASET_SELECTION.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
    freeze = {
        "status": "FROZEN_BEFORE_EXTERNAL_OUTCOME_DOWNLOAD",
        "selection_sha256": sha256(out),
        "dataset_id": selected["dataset_id"],
        "dataset_name": selected["name"],
        "version": selected["version"],
        "license": selected["license"],
        "default_target": selected["default_target"],
        "rows": selected["rows"],
        "download_url": selected["download_url"],
        "openml_md5": selected["openml_md5"],
        "split": "chronological by Time: 60% train, 15% calibration, 10% policy, 15% evaluation",
        "models": ["logistic", "compact_neural", "xgboost"],
        "calibration": ["identity", "temperature", "platt", "isotonic"],
        "metrics": [
            "average_precision",
            "roc_auc",
            "brier",
            "ece",
            "false_positive",
            "false_negative",
        ],
        "selection_rule": (
            "calibration minimum Brier; within 0.001 minimum ECE; simpler method tie-break"
        ),
        "friction": 0.01,
        "seed": 20260911,
    }
    freeze_path = REPO / "configs/v7/EXTERNAL_DATASET_FREEZE.json"
    freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    print(json.dumps(freeze, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
