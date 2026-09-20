"""Offline, aggregate-only audit of sealed V5 and validated post-hoc evidence.

Run with ``uv run --no-project --with duckdb python scripts/v5_posthoc_slicing_audit.py
--write`` (or ``--verify``). This never loads a model or generates predictions.
"""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, cast

import duckdb

REPO = Path(__file__).resolve().parents[1]
SEALED_TAG = "v5-edge-controlled-external-validated"
POSTHOC_TAG = "v5-operational-diagnostics-validated"
SEALED_COMMIT = "be7e28c1cf69058e4235e655ec1d74206e9401cb"
POSTHOC_COMMIT = "400d1c42371083880ec6c3ba7400cae2ac4130e4"
OUT = REPO / "artifacts/v5_posthoc"
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")
CLASS = "POSTHOC_DIAGNOSTIC"
MODELS = (
    "logistic_edge",
    "xgboost_edge",
    "catboost_edge",
    "tabm_edge",
    "tabm_mini_edge",
    "ft_transformer_edge",
    "tabpfn3_edge",
    "tabm_mini_edge_plain",
    "tabm_mini_edge_distilled",
)
PRIMARY_FAMILIES = (
    "temporal_slice",
    "amount_quantile_bin",
    "ProductCD",
    "card4",
    "card6",
    "email_presence_pattern",
    "missing_feature_count_bin",
)
SOURCE_FILES = (
    "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json",
    "FREEZE_MANIFEST_V5_EDGE_FINAL.json",
    "FREEZE_MANIFEST_V5_DISTILLATION_TEACHER.json",
    "RUN_STATE_V5.json",
    "artifacts/v5/CONTROLLED_EDGE_RESULTS.json",
    "artifacts/v5/POLICY_QUALIFICATION.json",
    "artifacts/v5/CANDIDATE_SELECTION_RESULTS.json",
    "artifacts/v5/DEVELOPMENT_RESULTS.json",
    "artifacts/v5/MODEL_RESOURCES_DEVELOPMENT.json",
    "artifacts/v5/NON_TABPFN_LOCKED_PREDICTIONS.json",
    "artifacts/v5/TABPFN3_DEVELOPMENT.json",
    "artifacts/v5/TABPFN3_LOCKED_PREDICTION.json",
    "artifacts/v5/TABPFN3_QUALIFICATION.json",
    "artifacts/v5/FINAL_EVIDENCE_MANIFEST.json",
    "artifacts/v5/POWER_LOSS_RECOVERY_AUDIT.json",
)
PARQUETS = (
    "slice_metrics.parquet",
    "temporal_slice_metrics.parquet",
    "intersection_slice_metrics.parquet",
    "disagreement_metrics.parquet",
    "calibration_metrics.parquet",
    "feature_drift.parquet",
    "score_drift.parquet",
    "false_positive_cases.parquet",
    "false_negative_cases.parquet",
    "operational_frontier.parquet",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=REPO)


def tagged_json(tag: str, relative: str) -> dict[str, Any]:
    sealed = git("show", f"{tag}:{relative}")
    if (REPO / relative).read_bytes() != sealed:
        raise RuntimeError(f"working copy differs from {tag}: {relative}")
    return cast(dict[str, Any], json.loads(sealed))


def rows(db: duckdb.DuckDBPyConnection, query: str) -> list[dict[str, Any]]:
    result = db.execute(query)
    columns = [column[0] for column in result.description]
    return [dict(zip(columns, record, strict=True)) for record in result.fetchall()]


def pctl(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[min(lower + 1, len(ordered) - 1)] * weight


def validate_sources() -> dict[str, str]:
    if git("rev-parse", f"{SEALED_TAG}^{{}}").decode().strip() != SEALED_COMMIT:
        raise RuntimeError("sealed tag moved")
    if git("rev-parse", f"{POSTHOC_TAG}^{{}}").decode().strip() != POSTHOC_COMMIT:
        raise RuntimeError("operational tag moved")
    source_hashes: dict[str, str] = {}
    for relative in SOURCE_FILES:
        tagged_json(SEALED_TAG, relative)
        source_hashes[relative] = sha256(REPO / relative)
    sealed_manifest = tagged_json(SEALED_TAG, "artifacts/v5/FINAL_EVIDENCE_MANIFEST.json")
    for absolute, record in sealed_manifest["files"].items():
        if not absolute.startswith(str(REPO) + "/"):
            continue
        relative = str(Path(absolute).relative_to(REPO))
        if digest(git("show", f"{SEALED_TAG}:{relative}")) != record["sha256"]:
            raise RuntimeError(f"sealed repository manifest mismatch: {relative}")
    posthoc_manifest = tagged_json(
        POSTHOC_TAG, "artifacts/v5_posthoc/POSTHOC_EVIDENCE_MANIFEST.json"
    )
    if posthoc_manifest["status"] != "PASS":
        raise RuntimeError("operational diagnostics were not validated")
    for relative, record in posthoc_manifest["files"].items():
        path = REPO / relative
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise RuntimeError(f"validated post-hoc artifact changed: {relative}")
    source_hashes["artifacts/v5_posthoc/POSTHOC_EVIDENCE_MANIFEST.json"] = sha256(
        OUT / "POSTHOC_EVIDENCE_MANIFEST.json"
    )
    for name in PARQUETS:
        source_hashes[f"artifacts/v5_posthoc/{name}"] = sha256(OUT / name)
    return source_hashes


def canonical_table(source_hashes: dict[str, str]) -> dict[str, Any]:
    sealed = {name: tagged_json(SEALED_TAG, name) for name in SOURCE_FILES}
    results = sealed["artifacts/v5/CONTROLLED_EDGE_RESULTS.json"]
    policy = sealed["artifacts/v5/POLICY_QUALIFICATION.json"]
    resources = sealed["artifacts/v5/MODEL_RESOURCES_DEVELOPMENT.json"]
    raw = sealed["artifacts/v5/NON_TABPFN_LOCKED_PREDICTIONS.json"]["predictions"]
    tab_dev = sealed["artifacts/v5/TABPFN3_DEVELOPMENT.json"]
    tab_locked = sealed["artifacts/v5/TABPFN3_LOCKED_PREDICTION.json"]
    freeze = sealed["FREEZE_MANIFEST_V5_EDGE_FINAL.json"]
    manifest = sealed["artifacts/v5/FINAL_EVIDENCE_MANIFEST.json"]
    freeze_hash = source_hashes["FREEZE_MANIFEST_V5_EDGE_FINAL.json"]
    if results["freeze_b_sha256"] != freeze_hash:
        raise RuntimeError("locked result is not bound to corrected Freeze B")
    if (
        freeze["policy_qualification_sha256"]
        != source_hashes["artifacts/v5/POLICY_QUALIFICATION.json"]
    ):
        raise RuntimeError("Freeze B policy binding mismatch")
    if (
        freeze["candidate_selection_sha256"]
        != source_hashes["artifacts/v5/CANDIDATE_SELECTION_RESULTS.json"]
    ):
        raise RuntimeError("Freeze B candidate binding mismatch")
    development = sealed["artifacts/v5/DEVELOPMENT_RESULTS.json"]
    if (
        development["distillation"]["teacher_freeze_sha256"]
        != source_hashes["FREEZE_MANIFEST_V5_DISTILLATION_TEACHER.json"]
    ):
        raise RuntimeError("distillation teacher freeze binding mismatch")
    tab_qualification = sealed["artifacts/v5/TABPFN3_QUALIFICATION.json"]
    if tab_qualification["checkpoint"]["sha256"] != tab_dev["checkpoint_sha256"]:
        raise RuntimeError("TabPFN checkpoint binding mismatch")
    if sealed["RUN_STATE_V5.json"]["scientific_decision"] != "INCONCLUSIVE_EDGE":
        raise RuntimeError("unexpected sealed decision")
    models = []
    for name in MODELS:
        result = results["results"][name]
        qualification = policy[name]
        if result["calibrator"] != qualification["calibrator"]:
            raise RuntimeError(f"calibrator mismatch: {name}")
        budgets = {}
        for budget, performance in result["matched_friction"].items():
            if performance["threshold"] != qualification["thresholds"][budget]:
                raise RuntimeError(f"frozen threshold mismatch: {name}, {budget}")
            budgets[budget] = performance
        resource = tab_dev["resource"] if name == "tabpfn3_edge" else resources[name]
        inference = tab_locked["resource"] if name == "tabpfn3_edge" else raw[name]
        artifact = freeze["model_artifacts"][name]
        size = (
            manifest["files"][artifact["path"]]["size_bytes"]
            if name == "tabpfn3_edge"
            else resource["artifact_size_bytes"]
        )
        models.append(
            {
                "model": name,
                "comparison_role": (
                    "CONTROLLED_EDGE_FINALIST" if name in MODELS[:7] else "DISTILLATION_DIAGNOSTIC"
                ),
                "feature_contract": result["contract"],
                "feature_count": 14,
                "calibrator": result["calibrator"],
                "metrics": result["metrics"],
                "frozen_policy_by_legitimate_friction_budget": budgets,
                "fit_seconds": resource["fit_seconds"],
                "locked_raw_inference_seconds": inference["inference_seconds"],
                "locked_raw_inference_rows": inference["inference_rows"]
                if name == "tabpfn3_edge"
                else inference["rows"],
                "peak_vram_bytes": resource["peak_vram_bytes"],
                "peak_vram_method": resource["peak_vram_method"],
                "artifact_size_bytes": size,
                "artifact_kind": artifact["kind"],
                "tabpfn_checkpoint_size_bytes": (
                    manifest["files"][
                        str(RUNTIME / "models/tabpfn-v5/tabpfn-v3-classifier-v3_default.ckpt")
                    ]["size_bytes"]
                    if name == "tabpfn3_edge"
                    else None
                ),
            }
        )
    return {
        "analysis_class": CLASS,
        "sealed_tag": SEALED_TAG,
        "sealed_commit": SEALED_COMMIT,
        "protocol_id": results["protocol_id"],
        "freeze_b_sha256": freeze_hash,
        "evidence_class": results["evidence_class"],
        "locked_role": results["role"],
        "locked_rows": results["rows"],
        "models": models,
        "point_estimate_leader": max(models[:7], key=lambda x: x["metrics"]["average_precision"])[
            "model"
        ],
        "controlled_edge_decision": results["best_controlled_edge_decision"],
        "leader_vs_runner_up": results["leader_vs_runner_up"],
        "distillation": results["distillation"],
        "tabpfn_foundation_baseline": results["tabpfn_foundation_baseline"],
        "full_vs_edge_information_gap": results["full_vs_edge_information_gap"],
        "source_sha256": {name: source_hashes[name] for name in SOURCE_FILES},
    }


def input_manifest(source_hashes: dict[str, str]) -> dict[str, Any]:
    final = tagged_json(SEALED_TAG, "artifacts/v5/FINAL_EVIDENCE_MANIFEST.json")
    recovery = tagged_json(SEALED_TAG, "artifacts/v5/POWER_LOSS_RECOVERY_AUDIT.json")
    results = tagged_json(SEALED_TAG, "artifacts/v5/CONTROLLED_EDGE_RESULTS.json")
    runtime_records = {
        name: record for name, record in final["files"].items() if name.startswith(str(RUNTIME))
    }
    missing = [name for name in runtime_records if not Path(name).is_file()]
    present = [name for name in runtime_records if Path(name).is_file()]
    changed = [name for name in present if sha256(Path(name)) != runtime_records[name]["sha256"]]
    lfs = b"filter=lfs" in (REPO / ".gitattributes").read_bytes()
    tracked_arrays = git("ls-files", "*.npy", "*.npz").decode().splitlines()
    details: dict[str, dict[str, Any]] = {}

    def add_input(name: str, path: str, expected_hash: str, role: str) -> None:
        target = Path(path)
        if not target.is_file():
            status = "MISSING_RUNTIME" if str(target).startswith(str(RUNTIME)) else "UNAVAILABLE"
        else:
            status = "AVAILABLE_HASH_VERIFIED" if sha256(target) == expected_hash else "UNAVAILABLE"
        details[name] = {
            "path": path,
            "expected_sha256": expected_hash,
            "status": status,
            "role": role,
        }

    for name in MODELS:
        prediction = results["results"][name]
        add_input(
            f"locked_calibrated_prediction_{name}",
            prediction["prediction_artifact"],
            prediction["prediction_sha256"],
            "LOCKED_FUTURE_V5 aligned scores and row index",
        )
    for key, role in (
        ("labels", "all temporal roles"),
        ("transaction_dt", "chronology"),
        ("transaction_id", "transaction linkage"),
        ("edge", "IEEE_EDGE features"),
        ("full", "IEEE_FULL reference features"),
    ):
        record = recovery["data"][key]
        add_input(key, record["path"], record["sha256"], role)
    roles = recovery["data"]["roles"]
    add_input(
        "role_indices", roles["indices_path"], roles["indices_sha256"], "FIT and LOCKED_FUTURE_V5"
    )
    checkpoint_path = str(RUNTIME / "models/tabpfn-v5/tabpfn-v3-classifier-v3_default.ckpt")
    add_input(
        "tabpfn_checkpoint",
        checkpoint_path,
        final["files"][checkpoint_path]["sha256"],
        "licensed TabPFN-3 weights",
    )
    for name in MODELS:
        policy_path = str(RUNTIME / f"models/v5/policies/{name}.joblib")
        add_input(
            f"policy_bundle_{name}",
            policy_path,
            final["files"][policy_path]["sha256"],
            "model-specific frozen calibrator and thresholds",
        )
    details["global_frozen_thresholds"] = {
        "path": "artifacts/v5/POLICY_QUALIFICATION.json",
        "expected_sha256": source_hashes["artifacts/v5/POLICY_QUALIFICATION.json"],
        "status": "AVAILABLE_REPO_TRACKED",
        "role": "all five frozen legitimate-friction budgets",
    }
    details["coded_fp_fn_case_tables"] = {
        "path": "artifacts/v5_posthoc/{false_positive_cases,false_negative_cases}.parquet",
        "status": "AVAILABLE_EXISTING_POSTHOC",
        "role": "selected error rows only; cannot reconstruct TP/TN or full predictions",
    }
    details["fit_only_ood_slice_definitions"] = {
        "path": None,
        "status": "UNAVAILABLE",
        "role": "requested successor diagnostic",
    }

    def group_status(names: list[str]) -> str:
        statuses = [details[name]["status"] for name in names]
        if all(status == "AVAILABLE_HASH_VERIFIED" for status in statuses):
            return "AVAILABLE_HASH_VERIFIED"
        if "MISSING_RUNTIME" in statuses:
            return "MISSING_RUNTIME"
        return "UNAVAILABLE"

    prediction_status = group_status([f"locked_calibrated_prediction_{name}" for name in MODELS])
    row_status = group_status(["labels", "transaction_dt", "transaction_id", "role_indices"])
    feature_status = group_status(["edge", "role_indices"])
    model_status = group_status(
        ["tabpfn_checkpoint", *[f"policy_bundle_{name}" for name in MODELS]]
    )
    return {
        "analysis_class": CLASS,
        "sealed_tag": SEALED_TAG,
        "operational_tag": POSTHOC_TAG,
        "runtime_root": str(RUNTIME),
        "runtime_manifest_files": len(runtime_records),
        "runtime_present": len(present),
        "runtime_missing": len(missing),
        "runtime_hash_mismatch": changed,
        "git_lfs_configured_for_this_repo": lfs,
        "tracked_npy_npz": tracked_arrays,
        "inputs": {
            "canonical_aggregate_results": "AVAILABLE_HASH_VERIFIED",
            "frozen_thresholds_in_policy_json": "AVAILABLE_HASH_VERIFIED",
            "validated_posthoc_aggregate_parquet": "AVAILABLE_EXISTING_POSTHOC",
            "validated_posthoc_coded_fp_fn_cases": "AVAILABLE_EXISTING_POSTHOC",
            "locked_aligned_prediction_arrays": prediction_status,
            "locked_row_index_transaction_id_labels_transaction_dt": row_status,
            "ieee_edge_source_features_and_fit_reference": feature_status,
            "tabpfn_checkpoint_and_policy_bundles": model_status,
        },
        "input_details": details,
        "blocked_row_level_analysis": "BLOCKED_MISSING_ROW_LEVEL_EVIDENCE"
        if prediction_status != "AVAILABLE_HASH_VERIFIED" or row_status != "AVAILABLE_HASH_VERIFIED"
        else None,
        "source_sha256": source_hashes,
    }


def aggregate_audit(db: duckdb.DuckDBPyConnection, source_hashes: dict[str, str]) -> dict[str, Any]:
    sealed_result = tagged_json(SEALED_TAG, "artifacts/v5/CONTROLLED_EDGE_RESULTS.json")
    locked_catboost = sealed_result["results"]["catboost_edge"]
    locked_policy = locked_catboost["matched_friction"]["0.01"]
    locked_rows = sealed_result["rows"]
    fraud_rows = round(locked_rows * locked_catboost["metrics"]["prevalence"])
    legitimate_rows = locked_rows - fraud_rows
    tp = round(fraud_rows * locked_policy["fraud_capture"])
    total_fp = locked_policy["review_count"] - tp
    total_fn = fraud_rows - tp
    base = f"read_parquet('{OUT / 'slice_metrics.parquet'}')"
    temporal = rows(
        db,
        f"SELECT model,slice_value,n,fraud_count,average_precision,ap_ci_low,ap_ci_high,"
        f"frozen_policy_fraud_capture,capture_ci_low,capture_ci_high,legitimate_friction,ece "
        f"FROM read_parquet('{OUT / 'temporal_slice_metrics.parquet'}') ORDER BY model,slice_value",
    )
    qualified = rows(
        db,
        f"SELECT model,slice_family,slice_value,n,fraud_count,legitimate_count,"
        f"average_precision,frozen_policy_fraud_capture,legitimate_friction,precision_ppv,"
        f"brier,ece FROM {base} WHERE n>=2000 AND fraud_count>=50 "
        f"AND slice_family IN {PRIMARY_FAMILIES} ORDER BY model,slice_family,slice_value",
    )
    overall_calibration = {
        row["model"]: row
        for row in rows(
            db,
            f"SELECT model,ece,brier FROM read_parquet('{OUT / 'calibration_metrics.parquet'}') "
            f"WHERE slice_family='overall'",
        )
    }
    overall_metrics = tagged_json(SEALED_TAG, "artifacts/v5/CONTROLLED_EDGE_RESULTS.json")[
        "results"
    ]

    def overview(
        selected_rows: list[dict[str, Any]], field: str, *, high_bad: bool = False
    ) -> dict[str, Any]:
        usable = [row for row in selected_rows if row[field] is not None]
        ordered = sorted(usable, key=lambda row: row[field], reverse=high_bad)
        return {
            "median_slice": pctl([row[field] for row in usable], 0.5),
            "p10_slice": pctl([row[field] for row in usable], 0.1),
            "p90_slice": pctl([row[field] for row in usable], 0.9),
            "worst_qualified_slice": ordered[0],
        }

    by_model: dict[str, Any] = {}
    for model in MODELS:
        selected = [row for row in qualified if row["model"] == model]
        if not selected:
            continue
        by_model[model] = {
            "qualified_slice_count": len(selected),
            "overall": {
                "average_precision": overall_metrics[model]["metrics"]["average_precision"],
                "fraud_capture": overall_metrics[model]["matched_friction"]["0.01"][
                    "fraud_capture"
                ],
                "legitimate_friction": overall_metrics[model]["matched_friction"]["0.01"][
                    "legitimate_friction"
                ],
                "ece_10_equal_width": overall_calibration[model]["ece"],
            },
            "average_precision": overview(selected, "average_precision"),
            "fraud_capture": overview(selected, "frozen_policy_fraud_capture"),
            "legitimate_friction": overview(selected, "legitimate_friction", high_bad=True),
            "ece": overview(selected, "ece", high_bad=True),
        }
    cat_temporal = [row for row in temporal if row["model"] == "catboost_edge"]
    intersections = rows(
        db,
        f"SELECT model,slice_family,slice_value,n,fraud_count,average_precision,"
        f"frozen_policy_fraud_capture,legitimate_friction "
        f"FROM read_parquet('{OUT / 'intersection_slice_metrics.parquet'}') "
        f"WHERE slice_family IN ('temporal_slice__x__amount_quantile_bin',"
        f"'ProductCD__x__amount_quantile_bin','card4__x__card6') "
        f"AND n>=2000 AND fraud_count>=50 ORDER BY model,slice_family,slice_value",
    )
    intersection_by_model: dict[str, Any] = {}
    for model in MODELS:
        model_rows = [row for row in intersections if row["model"] == model]
        intersection_by_model[model] = {
            "qualified_count": len(model_rows),
            "worst_friction": max(model_rows, key=lambda row: row["legitimate_friction"])
            if model_rows
            else None,
            "worst_capture": min(model_rows, key=lambda row: row["frozen_policy_fraud_capture"])
            if model_rows
            else None,
            "qualified_by_family": {
                family: sum(row["slice_family"] == family for row in model_rows)
                for family in (
                    "temporal_slice__x__amount_quantile_bin",
                    "ProductCD__x__amount_quantile_bin",
                    "card4__x__card6",
                )
            },
        }
    maximum_drawdown = max(
        (
            (
                early["average_precision"] - late["average_precision"],
                early["slice_value"],
                late["slice_value"],
            )
            for i, early in enumerate(cat_temporal)
            for late in cat_temporal[i + 1 :]
        ),
        key=lambda record: record[0],
    )
    product = rows(
        db,
        f"SELECT slice_value,n,fraud_count,legitimate_count,frozen_policy_fraud_capture,"
        f"legitimate_friction FROM {base} "
        f"WHERE model='catboost_edge' AND slice_family='ProductCD' ORDER BY slice_value",
    )
    amount = rows(
        db,
        f"SELECT SUM(n) AS n,SUM(fraud_count) AS fraud_count,"
        f"SUM(fraud_amount_captured) AS captured_fraud_transaction_amount,"
        f"SUM(total_fraud_amount) AS total_fraud_transaction_amount,"
        f"SUM(legitimate_transaction_amount_affected) AS legitimate_transaction_amount_routed_to_review "
        f"FROM {base} WHERE model='catboost_edge' AND slice_family='amount_quantile_bin'",
    )[0]
    amount["amount_weighted_capture"] = (
        amount["captured_fraud_transaction_amount"] / amount["total_fraud_transaction_amount"]
    )
    amount["count_weighted_capture"] = tp / fraud_rows
    amount["source_binning"] = (
        "POLICY-derived amount quantiles in validated operational diagnostics"
    )
    frozen_frontier = rows(
        db,
        f"SELECT review_count,fraud_count_captured,legitimate_transaction_count_affected,"
        f"fraud_amount_captured,legitimate_transaction_amount_affected "
        f"FROM read_parquet('{OUT / 'operational_frontier.parquet'}') "
        f"WHERE model='catboost_edge' AND canonical_frozen_policy=true",
    )
    if len(frozen_frontier) != 1:
        raise RuntimeError("missing unique frozen CatBoost operational record")
    independent = frozen_frontier[0]
    if (
        independent["review_count"] != locked_policy["review_count"]
        or independent["fraud_count_captured"] != tp
        or independent["legitimate_transaction_count_affected"] != total_fp
        or abs(independent["fraud_amount_captured"] - amount["captured_fraud_transaction_amount"])
        > 1e-7
        or abs(
            independent["legitimate_transaction_amount_affected"]
            - amount["legitimate_transaction_amount_routed_to_review"]
        )
        > 1e-7
    ):
        raise RuntimeError("amount-bin totals disagree with independent frozen frontier")
    product_errors = []
    for row in product:
        fp = round(row["legitimate_count"] * row["legitimate_friction"])
        fn = round(row["fraud_count"] * (1 - row["frozen_policy_fraud_capture"]))
        product_errors.append(
            {
                "slice": row["slice_value"],
                "n": row["n"],
                "fraud_count": row["fraud_count"],
                "support": "PRIMARY"
                if row["n"] >= 2000 and row["fraud_count"] >= 50
                else "EXPLORATORY",
                "false_positives": fp,
                "false_negatives": fn,
                "share_of_all_false_positives": fp / total_fp,
                "share_of_all_false_negatives": fn / total_fn,
            }
        )
    if (
        sum(row["false_positives"] for row in product_errors) != total_fp
        or sum(row["false_negatives"] for row in product_errors) != total_fn
    ):
        raise RuntimeError("ProductCD error decomposition does not partition sealed counts")
    disagreement = rows(
        db,
        f"SELECT record_type,cohort,n,fraud_count,legitimate_count,fraud_prevalence,"
        f"capacity,top_risk_jaccard,left_error_only,right_error_only,both_error "
        f"FROM read_parquet('{OUT / 'disagreement_metrics.parquet'}') "
        f"WHERE left_model='catboost_edge' AND right_model='tabpfn3_edge' ORDER BY record_type,cohort,capacity",
    )
    drift = rows(
        db,
        f"SELECT feature,feature_type,normalized_wasserstein,psi,jensen_shannon,"
        f"unseen_category_rate,missing_rate_change,severity "
        f"FROM read_parquet('{OUT / 'feature_drift.parquet'}') WHERE period='LOCKED_OVERALL'",
    )
    drift_numeric = max(
        (row for row in drift if row["normalized_wasserstein"] is not None),
        key=lambda row: row["normalized_wasserstein"],
    )
    drift_categorical = max(
        (row for row in drift if row["jensen_shannon"] is not None),
        key=lambda row: row["jensen_shannon"],
    )
    return {
        "analysis_class": CLASS,
        "support_rule": {
            "primary_n": 2000,
            "primary_fraud": 50,
            "exploratory_n": 500,
            "exploratory_fraud": 20,
        },
        "source_uses_existing_8_windows_and_policy_amount_bins": True,
        "temporal_catboost": cat_temporal,
        "temporal_catboost_max_prior_peak_to_later_trough_ap_drop": {
            "drop": maximum_drawdown[0],
            "from": maximum_drawdown[1],
            "to": maximum_drawdown[2],
        },
        "robustness_by_model": by_model,
        "existing_requested_intersections_by_model": intersection_by_model,
        "catboost_product_error_partition": product_errors,
        "catboost_overall_confusion_counts": {
            "tp": tp,
            "fp": total_fp,
            "fn": total_fn,
            "tn": legitimate_rows - total_fp,
        },
        "catboost_amount_at_frozen_1pct_policy": amount,
        "catboost_tabpfn_disagreement": disagreement,
        "policy_reference_drift": {
            "numeric_max_normalized_wasserstein": drift_numeric,
            "categorical_max_jensen_shannon": drift_categorical,
            "not_fit_reference": True,
        },
        "source_sha256": {
            k: v for k, v in source_hashes.items() if k.startswith("artifacts/v5_posthoc/")
        },
    }


def build() -> dict[str, dict[str, Any]]:
    hashes = validate_sources()
    db = duckdb.connect(database=":memory:")
    for name in PARQUETS:
        result = db.execute(f"SELECT count(*) FROM read_parquet('{OUT / name}')").fetchone()
        if result is None or result[0] == 0:
            raise RuntimeError(f"empty Parquet: {name}")
    return {
        "CANONICAL_METRIC_TABLE.json": canonical_table(hashes),
        "POSTHOC_INPUT_MANIFEST.json": input_manifest(hashes),
        "AGGREGATE_FAILURE_AUDIT.json": aggregate_audit(db, hashes),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    expected = build()
    for name, record in expected.items():
        path = OUT / name
        encoded = (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        if args.write:
            path.write_bytes(encoded)
        elif not path.is_file() or path.read_bytes() != encoded:
            raise RuntimeError(f"audit artifact differs from source evidence: {name}")
    print(
        json.dumps(
            {
                "status": "PASS",
                "mode": "write" if args.write else "verify",
                "artifacts": list(expected),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
