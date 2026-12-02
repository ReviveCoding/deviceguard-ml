"""End-to-end read-only operational analysis over sealed DeviceGuard artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from deviceguard.v7_ops.core import (
    band_table,
    classification_metrics,
    normalized_wasserstein,
    psi,
    reliability,
    review_frontier,
    safe_ratio,
    stable_top_mask,
)

SEED = 20260911
MODELS = (
    "v5_catboost",
    "v6_compact_raw",
    "v7_compact_calibrated",
    "v7_portable_xgboost",
)
EDGE_FEATURES = (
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
)
CATEGORICAL = ("ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain")
CAPACITY = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
TOP_FRACTIONS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10]
COST_FRACTIONS = [0.0, 0.0005, *CAPACITY, 0.10, 0.20, 0.50, 1.0]
COST_RATIOS = [1, 5, 10, 25, 50, 100]
SEVERITY_ORDER = {"INFO": 0, "WATCH": 1, "INVESTIGATE": 2, "ESCALATE": 3}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), indent=2, sort_keys=True) + "\n")


def write_table(root: Path, name: str, rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")


def alert_level(value: float, watch: float, investigate: float, escalate: float) -> str:
    if value >= escalate:
        return "ESCALATE"
    if value >= investigate:
        return "INVESTIGATE"
    if value >= watch:
        return "WATCH"
    return "INFO"


def metric_alert_level(value: float, metric: str, thresholds: dict[str, dict[str, float]]) -> str:
    frozen = thresholds[metric]
    return alert_level(value, frozen["WATCH"], frozen["INVESTIGATE"], frozen["ESCALATE"])


def maximum_severity(levels: list[str]) -> str:
    return max(levels, key=SEVERITY_ORDER.__getitem__)


def alert_row(
    domain: str,
    subject: str,
    window: int | None,
    metric: str,
    value: float,
    thresholds: dict[str, dict[str, float]],
) -> dict[str, Any]:
    frozen = thresholds[metric]
    return {
        "domain": domain,
        "subject": subject,
        "window": window,
        "metric": metric,
        "value": value,
        "alert_level": metric_alert_level(value, metric, thresholds),
        "watch_threshold": frozen["WATCH"],
        "investigate_threshold": frozen["INVESTIGATE"],
        "escalate_threshold": frozen["ESCALATE"],
        "threshold_source": (
            "OPERATIONS_FREEZE.json; internal diagnostic, not Apple or industry standard"
        ),
    }


def stable_windows(times: np.ndarray, count: int = 8) -> list[np.ndarray]:
    order = np.argsort(times, kind="stable")
    return [np.asarray(part, dtype=np.int64) for part in np.array_split(order, count)]


def quantile_labels(values: np.ndarray, reference: np.ndarray, count: int = 4) -> np.ndarray:
    finite_reference = reference[np.isfinite(reference)]
    edges = np.unique(np.quantile(finite_reference, np.linspace(0.0, 1.0, count + 1)[1:-1]))
    return np.digitize(values, edges).astype(str)


def calibration_ci(labels: np.ndarray, scores: np.ndarray, times: np.ndarray) -> dict[str, Any]:
    """Vectorized contiguous-block intervals for Brier and fixed-bin ECE."""
    order = np.argsort(times, kind="stable")
    parts = np.array_split(order, min(24, len(order)))
    bin_id = np.minimum((np.clip(scores, 0.0, 1.0) * 10).astype(int), 9)
    aggregates = []
    for part in parts:
        count = np.bincount(bin_id[part], minlength=10).astype(float)
        label_sum = np.bincount(bin_id[part], weights=labels[part], minlength=10)
        score_sum = np.bincount(bin_id[part], weights=scores[part], minlength=10)
        aggregates.append(
            (
                len(part),
                float(np.sum((scores[part] - labels[part]) ** 2)),
                count,
                label_sum,
                score_sum,
            )
        )
    rng = np.random.default_rng(SEED)
    weights = np.zeros((1000, len(parts)), dtype=np.int16)
    for row in range(1000):
        weights[row] = np.bincount(rng.integers(0, len(parts), len(parts)), minlength=len(parts))
    sizes = np.asarray([row[0] for row in aggregates], dtype=float)
    squared = np.asarray([row[1] for row in aggregates], dtype=float)
    labels_by_bin = np.stack([row[3] for row in aggregates])
    scores_by_bin = np.stack([row[4] for row in aggregates])
    total_n = weights @ sizes
    brier = (weights @ squared) / total_n
    boot_labels = weights @ labels_by_bin
    boot_scores = weights @ scores_by_bin
    with np.errstate(divide="ignore", invalid="ignore"):
        ece_values = np.nansum(np.abs(boot_labels - boot_scores), axis=1) / total_n
    return {
        "method": "1000-replicate 24-contiguous-temporal-block bootstrap",
        "brier_lower_95": float(np.quantile(brier, 0.025)),
        "brier_upper_95": float(np.quantile(brier, 0.975)),
        "ece_lower_95": float(np.quantile(ece_values, 0.025)),
        "ece_upper_95": float(np.quantile(ece_values, 0.975)),
    }


def support_tier(labels: np.ndarray) -> str:
    rows, fraud = len(labels), int(labels.sum())
    if rows >= 1000 and fraud >= 30:
        return "PRIMARY"
    if rows >= 500 and fraud >= 15:
        return "EXPLORATORY_DO_NOT_RANK"
    return "SUPPRESSED"


def load_internal(repo: Path, runtime: Path) -> dict[str, Any]:
    locked_file = np.load(runtime / "data/validated/v5/role_indices.npz")
    locked = np.asarray(locked_file["LOCKED_FUTURE_V5"], dtype=np.int64)
    fit = np.asarray(locked_file["FIT"], dtype=np.int64)
    matrix_all = np.load(runtime / "data/curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    labels_all = np.load(runtime / "data/curated/v5/labels.npy", mmap_mode="r")
    times_all = np.load(runtime / "data/curated/v5/transaction_dt.npy", mmap_mode="r")
    transaction_ids = np.load(runtime / "data/curated/v5/transaction_id.npy", mmap_mode="r")
    v5 = np.load(runtime / "runs/v5/locked_predictions/catboost_edge.npz")
    if not np.array_equal(v5["row_index"], locked):
        raise RuntimeError("V5 row order does not match locked role")
    v7 = np.load(runtime / "runs/v7/canonical_scores/v7_calibrated_scores.npz")
    labels = np.asarray(labels_all[locked], dtype=np.int8)
    if not np.array_equal(labels, v7["labels"]):
        raise RuntimeError("V7 sealed labels do not match locked role")
    scores = {
        "v5_catboost": np.asarray(v5["calibrated_score"], dtype=np.float64),
        "v6_compact_raw": np.asarray(
            np.load(runtime / "runs/v6/locked_scores/compact_mlp_distilled__LOCKED_FUTURE_V5.npy"),
            dtype=np.float64,
        ),
        "v7_compact_calibrated": np.asarray(v7["compact_calibrated"], dtype=np.float64),
        "v7_portable_xgboost": np.asarray(v7["xgboost_calibrated"], dtype=np.float64),
    }
    canonical = json.loads((repo / "artifacts/v7/CANONICAL_RESULTS.json").read_text())
    v5_result = json.loads((repo / "artifacts/v5/CONTROLLED_EDGE_RESULTS.json").read_text())
    thresholds = {
        "v5_catboost": float(
            v5_result["results"]["catboost_edge"]["matched_friction"]["0.01"]["threshold"]
        ),
        "v6_compact_raw": float(
            np.min(scores["v6_compact_raw"][stable_top_mask(scores["v6_compact_raw"], 0.01)])
        ),
        "v7_compact_calibrated": float(canonical["thresholds"]["v7_compact_calibrated"]),
        "v7_portable_xgboost": float(
            canonical["thresholds"]["v7_xgboost_coreml_compat_calibrated"]
        ),
    }
    raw_path = runtime / "data/validated/v4/train_transaction.parquet"
    raw_all = pd.read_parquet(raw_path, columns=["TransactionID", *EDGE_FEATURES])
    if not np.array_equal(raw_all["TransactionID"].to_numpy(dtype=np.int64), transaction_ids):
        raise RuntimeError("raw transaction rows do not align to curated rows")
    return {
        "locked": locked,
        "fit": fit,
        "labels": labels,
        "times": np.asarray(times_all[locked], dtype=np.float64),
        "transaction_id": np.asarray(transaction_ids[locked], dtype=np.int64),
        "encoded": np.asarray(matrix_all[locked], dtype=np.float64),
        "encoded_fit": np.asarray(matrix_all[fit], dtype=np.float64),
        "raw": raw_all.iloc[locked].reset_index(drop=True),
        "raw_fit": raw_all.iloc[fit].reset_index(drop=True),
        "scores": scores,
        "thresholds": thresholds,
    }


def ranking_and_capacity(data: dict[str, Any], artifact: Path) -> dict[str, Any]:
    labels, amounts = data["labels"], data["raw"]["TransactionAmt"].to_numpy(float)
    band_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []
    frontier_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    for model, scores in data["scores"].items():
        for bands, name in ((10, "decile"), (20, "ventile")):
            band_rows.extend(
                {"model": model, "band_scheme": name, **row}
                for row in band_table(labels, scores, amounts, bands)
            )
        for fraction in TOP_FRACTIONS:
            selected = stable_top_mask(scores, fraction)
            top_rows.append(
                {
                    "model": model,
                    "top_fraction": fraction,
                    **classification_metrics(labels, scores, selected, amounts),
                }
            )
        frontier_rows.extend(
            {"model": model, "scenario": "ALLOW_REVIEW_HIGH_RISK_ACTION_GENERIC", **row}
            for row in review_frontier(labels, scores, amounts, CAPACITY)
        )
        high = stable_top_mask(scores, 0.001)
        review_inclusive = stable_top_mask(scores, 0.01)
        for action, mask in {
            "HIGH_RISK_ACTION": high,
            "REVIEW": review_inclusive & ~high,
            "ALLOW": ~review_inclusive,
        }.items():
            scenario_rows.append(
                {
                    "model": model,
                    "action": action,
                    "generic_scenario_only": True,
                    "not_Apple_block_policy": True,
                    "row_count": int(mask.sum()),
                    "fraud_count": int(labels[mask].sum()),
                    "fraud_prevalence": float(labels[mask].mean()),
                    "transaction_amount_sum_descriptive": float(amounts[mask].sum()),
                }
            )
    write_table(artifact, "risk_bands.parquet", band_rows)
    write_table(artifact, "top_rank_capture.parquet", top_rows)
    write_table(artifact, "review_capacity_frontier.parquet", frontier_rows)
    write_table(artifact, "generic_action_scenario.parquet", scenario_rows)
    return {
        "risk_bands": band_rows,
        "top_rank": top_rows,
        "frontier": frontier_rows,
        "generic_action_scenario": scenario_rows,
    }


def temporal_stability(data: dict[str, Any], artifact: Path) -> list[dict[str, Any]]:
    labels, times = data["labels"], data["times"]
    rows: list[dict[str, Any]] = []
    for window_id, index in enumerate(stable_windows(times)):
        for model, scores in data["scores"].items():
            threshold = data["thresholds"][model]
            selected = scores[index] >= threshold
            metrics = classification_metrics(labels[index], scores[index], selected)
            legitimate = labels == 0
            base_friction = float(np.mean(scores[legitimate] >= threshold))
            legitimate_scores = scores[index][labels[index] == 0]
            rank = max(1, int(np.floor(base_friction * len(legitimate_scores))))
            ordered = np.sort(legitimate_scores)[::-1]
            diagnostic_threshold = float(ordered[min(rank - 1, len(ordered) - 1)])
            rows.append(
                {
                    "window": window_id,
                    "model": model,
                    "time_min": float(times[index].min()),
                    "time_max": float(times[index].max()),
                    "frozen_threshold": threshold,
                    "diagnostic_same_friction_threshold": diagnostic_threshold,
                    "diagnostic_label": "DO_NOT_USE_FOR_RETUNING",
                    "threshold_displacement": diagnostic_threshold - threshold,
                    "overall_reference_friction": base_friction,
                    "review_rate": float(selected.mean()),
                    **metrics,
                }
            )
    frame = pd.DataFrame(rows)
    for model in MODELS:
        base = frame[(frame.model == model) & (frame.window == 0)].iloc[0]
        mask = frame.model == model
        for metric in (
            "review_rate",
            "fraud_capture",
            "false_positive_rate",
            "precision",
            "brier",
            "ece",
        ):
            source = "queue_count" if metric == "review_rate" else metric
            values = frame.loc[mask, source].astype(float)
            if metric == "review_rate":
                values = values / frame.loc[mask, "rows"].astype(float)
                base_value = float(base["queue_count"] / base["rows"])
            else:
                base_value = float(base[source])
            frame.loc[mask, metric + "_drift_from_window0"] = values - base_value
    rows = frame.to_dict("records")
    write_table(artifact, "threshold_temporal_stability.parquet", rows)
    return rows


def feature_health(
    data: dict[str, Any],
    artifact: Path,
    alert_thresholds: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    windows = stable_windows(data["times"])
    first, last = windows[0], windows[-1]
    raw, raw_fit = data["raw"], data["raw_fit"]
    rows: list[dict[str, Any]] = []
    high_features: set[str] = set()
    for feature in EDGE_FEATURES:
        fit_values = raw_fit[feature]
        current = raw[feature]
        missing_fit = float(fit_values.isna().mean())
        missing_locked = float(current.isna().mean())
        row: dict[str, Any] = {
            "feature": feature,
            "missingness_fit": missing_fit,
            "missingness_locked": missing_locked,
            "missingness_absolute_change": abs(missing_locked - missing_fit),
            "nonfinite_encoded": int(
                (~np.isfinite(data["encoded"][:, EDGE_FEATURES.index(feature)])).sum()
            ),
        }
        if feature in CATEGORICAL:
            seen = set(fit_values.dropna().astype(str))
            unseen = ~current.fillna("__MISSING__").astype(str).isin(seen | {"__MISSING__"})
            row["unseen_category_rate"] = float(unseen.mean())
            row["psi_first_vs_last"] = None
            row["normalized_wasserstein_first_vs_last"] = None
        else:
            fill = float(fit_values.median())
            values = current.fillna(fill).to_numpy(float)
            row["unseen_category_rate"] = None
            row["psi_first_vs_last"] = psi(values[first], values[last])
            row["normalized_wasserstein_first_vs_last"] = normalized_wasserstein(
                values[first], values[last]
            )
            row["development_range_violation_rate"] = float(
                ((values < float(fit_values.min())) | (values > float(fit_values.max()))).mean()
            )
            if (
                row["psi_first_vs_last"] >= 0.20
                or row["normalized_wasserstein_first_vs_last"] >= 0.25
            ):
                high_features.add(feature)
        metric_levels = [
            metric_alert_level(
                float(row["missingness_absolute_change"]),
                "missingness_absolute_change",
                alert_thresholds,
            )
        ]
        if row.get("unseen_category_rate") is not None:
            metric_levels.append(
                metric_alert_level(
                    float(row["unseen_category_rate"]),
                    "unseen_category_rate",
                    alert_thresholds,
                )
            )
        if row.get("development_range_violation_rate") is not None:
            metric_levels.append(
                metric_alert_level(
                    float(row["development_range_violation_rate"]),
                    "development_range_violation_rate",
                    alert_thresholds,
                )
            )
        row["alert_level"] = maximum_severity(metric_levels)
        row["alert_threshold_source"] = (
            "maximum severity after metric-specific OPERATIONS_FREEZE.json thresholds"
        )
        rows.append(row)
    high_mask = np.zeros(len(raw), dtype=bool)
    for feature in high_features:
        values = raw[feature].fillna(raw_fit[feature].median()).to_numpy(float)
        lo, hi = np.quantile(values[first], [0.01, 0.99])
        high_mask |= (values < lo) | (values > hi)
    write_table(artifact, "feature_data_quality_drift.parquet", rows)
    return rows, high_mask


def failure_forensics(
    data: dict[str, Any], high_drift: np.ndarray, artifact: Path
) -> dict[str, Any]:
    labels, raw, scores_by_model = data["labels"], data["raw"], data["scores"]
    missing = raw[list(EDGE_FEATURES)].isna().sum(axis=1).to_numpy()
    missing_heavy = missing >= np.quantile(missing, 0.90)
    amount = raw["TransactionAmt"].to_numpy(float)
    high_amount = amount >= np.nanquantile(amount, 0.90)
    late = np.zeros(len(labels), dtype=bool)
    for index in stable_windows(data["times"])[-2:]:
        late[index] = True
    rare = np.zeros(len(labels), dtype=bool)
    for feature in CATEGORICAL:
        counts = data["raw_fit"][feature].astype(str).value_counts()
        rare |= raw[feature].astype(str).map(counts).fillna(0).to_numpy() < 100
    selected_all = {
        name: values >= data["thresholds"][name] for name, values in scores_by_model.items()
    }
    taxonomy: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for model, scores in scores_by_model.items():
        selected = selected_all[model]
        fp = selected & (labels == 0)
        fn = ~selected & (labels == 1)
        disagreement = np.zeros(len(labels), dtype=bool)
        for other, mask in selected_all.items():
            if other != model:
                disagreement |= mask
        fp_high_conf = fp & (scores >= np.quantile(scores[fp], 0.90)) if fp.any() else fp
        fn_low = fn & (scores <= np.quantile(scores[fn], 0.10)) if fn.any() else fn
        cohorts = {
            "FP_highest_confidence": fp_high_conf,
            "FP_high_TransactionAmt": fp & high_amount,
            "FP_late_period": fp & late,
            "FP_missing_heavy": fp & missing_heavy,
            "FP_rare_or_unseen_category": fp & rare,
            "FP_high_drift": fp & high_drift,
            "FN_lowest_score_fraud": fn_low,
            "FN_high_TransactionAmt": fn & high_amount,
            "FN_late_period": fn & late,
            "FN_missing_heavy": fn & missing_heavy,
            "FN_rare_or_unseen_category": fn & rare,
            "FN_model_disagreement": fn & disagreement,
        }
        for cohort, mask in cohorts.items():
            taxonomy.append(
                {
                    "model": model,
                    "cohort": cohort,
                    "support": int(mask.sum()),
                    "parent_error_support": int(fp.sum() if cohort.startswith("FP") else fn.sum()),
                }
            )
            index = np.flatnonzero(mask)
            order = index[np.argsort(scores[index])[:: -1 if cohort.startswith("FP") else 1]][:200]
            for row in order:
                cases.append(
                    {
                        "model": model,
                        "cohort": cohort,
                        "transaction_id": int(data["transaction_id"][row]),
                        "time": float(data["times"][row]),
                        "score": float(scores[row]),
                        "TransactionAmt": float(amount[row]),
                        "missing_count": int(missing[row]),
                    }
                )
    write_table(artifact, "failure_taxonomy.parquet", taxonomy)
    write_table(artifact, "failure_cases.parquet", cases)
    return {"taxonomy": taxonomy, "cases": cases}


def attribution(
    data: dict[str, Any],
    runtime: Path,
    high_drift: np.ndarray,
    health: list[dict[str, Any]],
    artifact: Path,
) -> dict[str, Any]:
    model_path = runtime / "models/v7/xgboost_coreml_compat_v7.json"
    raw_path = runtime / "runs/v7/canonical_scores/xgboost_coreml_compat_raw.npy"
    booster = xgb.Booster()
    booster.load_model(model_path)
    matrix = xgb.DMatrix(data["encoded"], feature_names=list(EDGE_FEATURES))
    best_iteration = int(booster.attr("best_iteration") or -1)
    iteration_range = (0, best_iteration + 1) if best_iteration >= 0 else (0, 0)
    contributions = booster.predict(matrix, pred_contribs=True, iteration_range=iteration_range)
    margins = booster.predict(matrix, output_margin=True, iteration_range=iteration_range)
    sealed_raw = np.asarray(np.load(raw_path), dtype=float)
    predictions = booster.predict(matrix, iteration_range=iteration_range)
    if float(np.max(np.abs(predictions - sealed_raw))) > 1e-5:
        raise RuntimeError("sealed XGBoost model does not reproduce sealed raw predictions")
    labels = data["labels"]
    selected = data["scores"]["v7_portable_xgboost"] >= data["thresholds"]["v7_portable_xgboost"]
    raw = data["raw"]
    missing = raw[list(EDGE_FEATURES)].isna().sum(axis=1).to_numpy()
    windows = stable_windows(data["times"])
    masks = {
        "global": np.ones(len(labels), dtype=bool),
        "false_positive": selected & (labels == 0),
        "false_negative": ~selected & (labels == 1),
        "high_TransactionAmt": raw["TransactionAmt"].to_numpy(float)
        >= np.nanquantile(raw["TransactionAmt"], 0.90),
        "early_temporal": np.isin(np.arange(len(labels)), np.concatenate(windows[:2])),
        "late_temporal": np.isin(np.arange(len(labels)), np.concatenate(windows[-2:])),
        "missing_heavy": missing >= np.quantile(missing, 0.90),
        "high_drift": high_drift,
    }
    rows: list[dict[str, Any]] = []
    for profile, mask in masks.items():
        for feature_index, feature in enumerate(EDGE_FEATURES):
            rows.append(
                {
                    "profile": profile,
                    "feature": feature,
                    "support": int(mask.sum()),
                    "mean_absolute_contribution": float(
                        np.mean(np.abs(contributions[mask, feature_index]))
                    ),
                    "mean_contribution": float(np.mean(contributions[mask, feature_index])),
                }
            )
    write_table(artifact, "xgboost_attribution_profiles.parquet", rows)
    profile_map = {
        (row["profile"], row["feature"]): float(row["mean_absolute_contribution"]) for row in rows
    }
    health_map = {row["feature"]: row for row in health}
    comparison = []
    for feature in EDGE_FEATURES:
        feature_health_row = health_map[feature]
        early = profile_map[("early_temporal", feature)]
        late = profile_map[("late_temporal", feature)]
        comparison.append(
            {
                "feature": feature,
                "feature_psi_first_vs_last": feature_health_row.get("psi_first_vs_last"),
                "feature_normalized_wasserstein_first_vs_last": feature_health_row.get(
                    "normalized_wasserstein_first_vs_last"
                ),
                "early_mean_absolute_contribution": early,
                "late_mean_absolute_contribution": late,
                "attribution_drift_late_minus_early": late - early,
                "interpretation": "distribution/attribution association; not causal",
            }
        )
    write_table(artifact, "drift_attribution_comparison.parquet", comparison)
    result = {
        "method": "native_xgboost_pred_contribs",
        "interpretation": "associational contribution diagnostics; not causal",
        "model_sha256": sha256(model_path),
        "sealed_raw_sha256": sha256(raw_path),
        "tree_iteration_range": list(iteration_range),
        "max_absolute_prediction_replay_difference": float(
            np.max(np.abs(predictions - sealed_raw))
        ),
        "max_absolute_margin_additivity_error": float(
            np.max(np.abs(contributions.sum(axis=1) - margins))
        ),
        "profiles": rows,
        "drift_attribution_comparison": comparison,
    }
    write_json(artifact / "xgboost_attribution.json", result)
    return result


def monitoring(data: dict[str, Any], artifact: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    windows = stable_windows(data["times"])
    raw = data["raw"]
    for model, scores in data["scores"].items():
        reference = scores[windows[0]]
        risk_edges = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, 11)[1:-1]))
        for window_id, index in enumerate(windows):
            selected = scores[index] >= data["thresholds"][model]
            metrics = classification_metrics(data["labels"][index], scores[index], selected)
            risk = {
                f"risk_band_{band}_share": float(
                    np.mean(np.digitize(scores[index], risk_edges) == band)
                )
                for band in range(len(risk_edges) + 1)
            }
            rows.append(
                {
                    "model": model,
                    "window": window_id,
                    "time_min": float(data["times"][index].min()),
                    "time_max": float(data["times"][index].max()),
                    "score_mean": float(scores[index].mean()),
                    "score_p50": float(np.quantile(scores[index], 0.50)),
                    "score_p90": float(np.quantile(scores[index], 0.90)),
                    "score_p95": float(np.quantile(scores[index], 0.95)),
                    "score_p99": float(np.quantile(scores[index], 0.99)),
                    "score_psi": psi(reference, scores[index]),
                    "score_wasserstein": normalized_wasserstein(reference, scores[index]),
                    "raw_missingness": float(
                        raw.iloc[index][list(EDGE_FEATURES)].isna().mean().mean()
                    ),
                    **risk,
                    **metrics,
                }
            )
    write_table(artifact, "rolling_monitoring.parquet", rows)
    return rows


def rolling_data_monitoring(data: dict[str, Any], artifact: Path) -> list[dict[str, Any]]:
    """Windowed missingness, unseen-category, and numeric quantile diagnostics."""
    rows: list[dict[str, Any]] = []
    raw, fit = data["raw"], data["raw_fit"]
    windows = stable_windows(data["times"])
    for feature in EDGE_FEATURES:
        fit_series = fit[feature]
        seen = set(fit_series.dropna().astype(str))
        fill = float(fit_series.median()) if feature not in CATEGORICAL else 0.0
        reference = (
            raw.iloc[windows[0]][feature].fillna(fill).to_numpy(float)
            if feature not in CATEGORICAL
            else np.asarray([], dtype=float)
        )
        scale = (
            max(float(np.quantile(reference, 0.75) - np.quantile(reference, 0.25)), 1e-12)
            if feature not in CATEGORICAL
            else 1.0
        )
        for window_id, index in enumerate(windows):
            current = raw.iloc[index][feature]
            row: dict[str, Any] = {
                "window": window_id,
                "feature": feature,
                "row_count": len(index),
                "missingness": float(current.isna().mean()),
            }
            if feature in CATEGORICAL:
                row["unseen_category_rate"] = float(
                    (~current.dropna().astype(str).isin(seen)).sum() / len(current)
                )
            else:
                values = current.fillna(fill).to_numpy(float)
                row.update(
                    {
                        "unseen_category_rate": None,
                        "p10_normalized_shift": float(
                            (np.quantile(values, 0.10) - np.quantile(reference, 0.10)) / scale
                        ),
                        "p50_normalized_shift": float(
                            (np.quantile(values, 0.50) - np.quantile(reference, 0.50)) / scale
                        ),
                        "p90_normalized_shift": float(
                            (np.quantile(values, 0.90) - np.quantile(reference, 0.90)) / scale
                        ),
                        "psi": psi(reference, values),
                        "normalized_wasserstein": normalized_wasserstein(reference, values),
                    }
                )
            rows.append(row)
    write_table(artifact, "rolling_data_monitoring.parquet", rows)
    return rows


def calibration_slices(data: dict[str, Any], artifact: Path) -> list[dict[str, Any]]:
    raw, labels, times = data["raw"], data["labels"], data["times"]
    amount = raw["TransactionAmt"].to_numpy(float)
    missing = raw[list(EDGE_FEATURES)].isna().sum(axis=1).to_numpy(float)
    families: dict[str, np.ndarray] = {
        "temporal_window": np.empty(len(labels), dtype=object),
        "amount_quartile": quantile_labels(amount, amount),
        "amount_p90_tail": np.where(amount >= np.quantile(amount, 0.90), "p90_tail", "below_p90"),
        "ProductCD": raw["ProductCD"].fillna("MISSING").astype(str).to_numpy(),
        "missingness_quartile": quantile_labels(missing, missing),
        "missingness_p90_tail": np.where(
            missing >= np.quantile(missing, 0.90), "p90_tail", "below_p90"
        ),
    }
    for window_id, index in enumerate(stable_windows(times)):
        families["temporal_window"][index] = str(window_id)
    for feature in ("addr1", "addr2", "dist1", "dist2"):
        families[feature + "_availability"] = np.where(raw[feature].isna(), "missing", "present")
    rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    for family, values in families.items():
        for value in np.unique(values):
            mask = values == value
            tier = support_tier(labels[mask])
            for model, scores in data["scores"].items():
                base = {
                    "slice_family": family,
                    "slice": str(value),
                    "model": model,
                    "support_tier": tier,
                    "rows": int(mask.sum()),
                    "fraud": int(labels[mask].sum()),
                }
                if tier == "SUPPRESSED":
                    rows.append(base)
                    continue
                point = classification_metrics(labels[mask], scores[mask])
                ci = calibration_ci(labels[mask], scores[mask], times[mask])
                tail5 = stable_top_mask(scores[mask], 0.05)
                tail1 = stable_top_mask(scores[mask], 0.01)
                base.update(point)
                base.update(ci)
                base.update(
                    {
                        "top_5pct_mean_score": float(scores[mask][tail5].mean()),
                        "top_5pct_fraud_prevalence": float(labels[mask][tail5].mean()),
                        "top_1pct_mean_score": float(scores[mask][tail1].mean()),
                        "top_1pct_fraud_prevalence": float(labels[mask][tail1].mean()),
                    }
                )
                rows.append(base)
                reliability_rows.extend(
                    {"slice_family": family, "slice": str(value), "model": model, **item}
                    for item in reliability(labels[mask], scores[mask])
                )
    write_table(artifact, "calibration_slices.parquet", rows)
    write_table(artifact, "reliability_tables.parquet", reliability_rows)
    return rows


def champion_challenger(data: dict[str, Any], artifact: Path) -> list[dict[str, Any]]:
    labels = data["labels"]
    blocks = np.array_split(np.arange(len(labels)), 24)
    rng = np.random.default_rng(SEED)
    block_draws = [rng.integers(0, len(blocks), len(blocks)) for _ in range(1000)]
    draws = np.asarray(block_draws)
    fraud, legitimate = labels == 1, labels == 0
    label_totals = np.array([labels[block].sum() for block in blocks])
    denominators = np.maximum(1, label_totals[draws].sum(axis=1))
    # Cache masks within this call, bounded by 32 MiB even on large cohorts.
    mask_slots = min(len(MODELS) * len(CAPACITY), (32 << 20) // max(1, len(labels)))

    @lru_cache(maxsize=mask_slots)
    def selected(model: str, budget: float) -> np.ndarray:
        return stable_top_mask(data["scores"][model], budget)

    rows: list[dict[str, Any]] = []
    for left, right in combinations(MODELS, 2):
        rank_corr = float(spearmanr(data["scores"][left], data["scores"][right]).statistic)
        for budget in CAPACITY:
            a = selected(left, budget)
            b = selected(right, budget)
            changed = a ^ b
            common_tp = int((a & b & fraud).sum())
            common_fp = int((a & b & legitimate).sum())
            left_unique_tp = int((a & ~b & fraud).sum())
            right_unique_tp = int((b & ~a & fraud).sum())
            left_unique_fp = int((a & ~b & legitimate).sum())
            right_unique_fp = int((b & ~a & legitimate).sum())
            capture_delta = (b & fraud).astype(np.int64) - (a & fraud)
            delta_by_block = np.array([capture_delta[block].sum() for block in blocks])
            changes_by_block = np.array([changed[block].sum() for block in blocks])
            delta = delta_by_block[draws].sum(axis=1)
            change_counts = changes_by_block[draws].sum(axis=1)
            delta_samples = delta / denominators
            changed_samples = np.divide(
                1000.0 * delta,
                change_counts,
                out=np.zeros(len(draws)),
                where=change_counts != 0,
            )
            rows.append(
                {
                    "model_a": left,
                    "model_b": right,
                    "review_fraction": budget,
                    "spearman_rank_correlation": rank_corr,
                    "selected_set_jaccard": safe_ratio(int((a & b).sum()), int((a | b).sum())),
                    "common_tp": common_tp,
                    "model_a_unique_tp": left_unique_tp,
                    "model_b_unique_tp": right_unique_tp,
                    "common_fp": common_fp,
                    "model_a_unique_fp": left_unique_fp,
                    "model_b_unique_fp": right_unique_fp,
                    "model_a_unique_fn_recovery": right_unique_tp,
                    "model_b_unique_fn_recovery": left_unique_tp,
                    "incremental_fraud_per_1000_changed_decisions_b_minus_a": safe_ratio(
                        1000.0 * (right_unique_tp - left_unique_tp), int(changed.sum())
                    ),
                    "fraud_capture_difference_b_minus_a_lower_95": float(
                        np.quantile(delta_samples, 0.025)
                    ),
                    "fraud_capture_difference_b_minus_a_upper_95": float(
                        np.quantile(delta_samples, 0.975)
                    ),
                    "incremental_fraud_per_1000_changed_lower_95": float(
                        np.quantile(changed_samples, 0.025)
                    ),
                    "incremental_fraud_per_1000_changed_upper_95": float(
                        np.quantile(changed_samples, 0.975)
                    ),
                    "bootstrap_method": (
                        "paired 1000-replicate 24-contiguous-block; "
                        "fixed full-sample budget decisions"
                    ),
                }
            )
    write_table(artifact, "champion_challenger.parquet", rows)
    return rows


def cost_sensitivity(data: dict[str, Any], artifact: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    labels = data["labels"]
    for model, scores in data["scores"].items():
        for fraction in COST_FRACTIONS:
            selected = stable_top_mask(scores, fraction)
            fp = int((selected & (labels == 0)).sum())
            fn = int((~selected & (labels == 1)).sum())
            for ratio in COST_RATIOS:
                rows.append(
                    {
                        "label": "SCENARIO_ONLY_NOT_REAL_DOLLARS",
                        "model": model,
                        "review_fraction": fraction,
                        "fp_cost": 1,
                        "fn_cost_ratio": ratio,
                        "false_positive": fp,
                        "false_negative": fn,
                        "normalized_expected_classification_cost": (fp + ratio * fn) / len(labels),
                        "production_recommendation": False,
                    }
                )
    write_table(artifact, "cost_ratio_scenarios.parquet", rows)
    return rows


def mix_shift(data: dict[str, Any], artifact: Path) -> list[dict[str, Any]]:
    windows = stable_windows(data["times"])
    early, late = windows[0], windows[-1]
    raw = data["raw"]
    amount_bin = quantile_labels(
        raw["TransactionAmt"].to_numpy(float), raw["TransactionAmt"].to_numpy(float)
    )
    missing = raw[list(EDGE_FEATURES)].isna().sum(axis=1).to_numpy(float)
    missing_bin = quantile_labels(missing, missing)
    product = raw["ProductCD"].fillna("MISSING").astype(str).to_numpy()
    strata = np.asarray(
        [f"{a}|{m}|{p}" for a, m, p in zip(amount_bin, missing_bin, product, strict=True)]
    )
    early_share = pd.Series(strata[early]).value_counts(normalize=True)
    late_share = pd.Series(strata[late]).value_counts(normalize=True)
    weights = np.asarray(
        [early_share.get(value, 0.0) / late_share.get(value, np.inf) for value in strata[late]],
        dtype=float,
    )
    if weights.sum() == 0:
        raise RuntimeError("mix-shift reweighting has no common support")
    rows: list[dict[str, Any]] = []

    def value(
        metric_name: str,
        model_scores: np.ndarray,
        model_threshold: float,
        index: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> float:
        y, p = data["labels"][index], model_scores[index]
        if metric_name == "average_precision":
            return float(average_precision_score(y, p, sample_weight=sample_weight))
        if metric_name == "brier":
            error = (p - y) ** 2
            return float(np.average(error, weights=sample_weight))
        selected = p >= model_threshold
        if metric_name == "fraud_capture":
            fraud_weight = None if sample_weight is None else sample_weight[y == 1]
            return float(np.average(selected[y == 1], weights=fraud_weight))
        selected_weight = None if sample_weight is None else sample_weight[selected]
        return float(np.average(y[selected], weights=selected_weight)) if selected.any() else 0.0

    for model, scores in data["scores"].items():
        threshold = data["thresholds"][model]
        for metric in ("average_precision", "brier", "fraud_capture", "precision"):
            early_value = value(metric, scores, threshold, early)
            late_value = value(metric, scores, threshold, late)
            reweighted = value(metric, scores, threshold, late, weights)
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "early_reference": early_value,
                    "late_raw": late_value,
                    "late_reweighted_to_early_composition": reweighted,
                    "raw_metric_change": late_value - early_value,
                    "composition_explained_component": late_value - reweighted,
                    "residual_within_slice_component": reweighted - early_value,
                    "interpretation": "associational standardization; no causal interpretation",
                }
            )
    write_table(artifact, "mix_shift_decomposition.parquet", rows)
    return rows


def external_analysis(repo: Path, runtime: Path, artifact: Path) -> dict[str, Any]:
    sealed = np.load(runtime / "runs/v7/external_predictions.npz")
    labels = np.asarray(sealed["labels"], dtype=np.int8)
    raw = np.loadtxt(
        runtime / "data/v7/openml_42175_v1/CreditCardFraudDetection.arff",
        delimiter=",",
        skiprows=69,
        usecols=(0, 29, 30),
    )
    raw = raw[np.argsort(raw[:, 0], kind="stable")]
    evaluation = raw[int(0.85 * len(raw)) :]
    if not np.array_equal(evaluation[:, 2].astype(np.int8), labels):
        raise RuntimeError("external evaluation labels do not align")
    times, amounts = evaluation[:, 0], evaluation[:, 1]
    canonical = json.loads((repo / "external_validation/v7/EXTERNAL_VALIDATION.json").read_text())
    thresholds = {row["model"]: float(row["threshold"]) for row in canonical["models"]}
    models = {
        name: np.asarray(sealed[name], dtype=float)
        for name in ("logistic", "compact_neural", "xgboost")
    }
    bands: list[dict[str, Any]] = []
    frontier: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    selected_all = {name: score >= thresholds[name] for name, score in models.items()}
    for name, scores in models.items():
        bands.extend({"model": name, **row} for row in band_table(labels, scores, amounts, 10))
        frontier.extend(
            {"model": name, **row} for row in review_frontier(labels, scores, amounts, CAPACITY)
        )
        reliability_rows.extend({"model": name, **row} for row in reliability(labels, scores))
        for window, index in enumerate(stable_windows(times)):
            tier = support_tier(labels[index])
            row = {
                "model": name,
                "window": window,
                "support_tier": tier,
                "rows": len(index),
                "fraud": int(labels[index].sum()),
            }
            if tier != "SUPPRESSED":
                row.update(
                    classification_metrics(
                        labels[index], scores[index], scores[index] >= thresholds[name]
                    )
                )
            windows.append(row)
        fp = selected_all[name] & (labels == 0)
        fn = ~selected_all[name] & (labels == 1)
        other_selected = np.logical_or.reduce(
            [mask for other, mask in selected_all.items() if other != name]
        )
        failures.extend(
            [
                {"model": name, "cohort": "false_positive", "support": int(fp.sum())},
                {"model": name, "cohort": "false_negative", "support": int(fn.sum())},
                {
                    "model": name,
                    "cohort": "late_period_false_positive",
                    "support": int((fp & (times >= np.quantile(times, 0.75))).sum()),
                },
                {
                    "model": name,
                    "cohort": "late_period_false_negative",
                    "support": int((fn & (times >= np.quantile(times, 0.75))).sum()),
                },
                {
                    "model": name,
                    "cohort": "model_disagreement_miss",
                    "support": int((fn & other_selected).sum()),
                },
                {
                    "model": name,
                    "cohort": "high_Amount_false_positive",
                    "support": int((fp & (amounts >= np.quantile(amounts, 0.90))).sum()),
                },
                {
                    "model": name,
                    "cohort": "high_Amount_false_negative",
                    "support": int((fn & (amounts >= np.quantile(amounts, 0.90))).sum()),
                },
            ]
        )
    disagreement = []
    for left, right in combinations(models, 2):
        a, b = selected_all[left], selected_all[right]
        disagreement.append(
            {
                "model_a": left,
                "model_b": right,
                "score_spearman": float(spearmanr(models[left], models[right]).statistic),
                "selected_set_jaccard": safe_ratio(int((a & b).sum()), int((a | b).sum())),
                "a_only_fraud": int((a & ~b & (labels == 1)).sum()),
                "b_only_fraud": int((b & ~a & (labels == 1)).sum()),
            }
        )
    for name, rows in (
        ("external_risk_deciles.parquet", bands),
        ("external_review_frontier.parquet", frontier),
        ("external_temporal_calibration.parquet", windows),
        ("external_failure_taxonomy.parquet", failures),
        ("external_model_disagreement.parquet", disagreement),
        ("external_reliability.parquet", reliability_rows),
    ):
        write_table(artifact, name, rows)
    return {
        "label": "EXTERNAL_PUBLIC_METHOD_VALIDATION_POSTHOC",
        "bands": bands,
        "frontier": frontier,
        "windows": windows,
        "failures": failures,
        "disagreement": disagreement,
        "reliability": reliability_rows,
    }


def federated_analysis(runtime: Path, artifact: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    rounds: list[dict[str, Any]] = []
    for path in sorted((runtime / "runs/v7/federated").glob("*.json")):
        item = json.loads(path.read_text())
        round_ap = [float(row["average_precision"]) for row in item["round_metrics"]]
        slope = float(np.polyfit(np.arange(1, len(round_ap) + 1), round_ap, 1)[0])
        privacy = item.get("privacy") or {}
        rows.append(
            {
                "run": path.stem,
                "design": item["design"],
                "mode": item["mode"],
                "noise_multiplier": item["noise_multiplier"],
                "epsilon": privacy.get("epsilon"),
                "final_ap": item["final"]["average_precision"],
                "final_brier": item["final"]["brier"],
                "final_ece": item["final"]["ece"],
                "convergence_ap_slope_per_round": slope,
                "client_ap_std": item["client_ap_std"],
                "worst_supported_client_ap": item["worst_supported_client_ap"],
                "wall_seconds": item["wall_seconds"],
                "communication_bytes_scope": (
                    "serialized model payload lower bound only; "
                    "complete SecAgg wire bytes unavailable"
                ),
            }
        )
        rounds.extend(
            {"run": path.stem, "design": item["design"], "mode": item["mode"], **row}
            for row in item["round_metrics"]
        )
    frame = pd.DataFrame(rows)
    comparisons: list[dict[str, Any]] = []
    for design in ("IID_LIKE", "NON_IID_TEMPORAL_CATEGORY"):
        for mode in ("baseline", "dp", "secagg", "dp_secagg"):
            part = frame[(frame.design == design) & (frame["mode"] == mode)]
            if len(part):
                comparisons.append(
                    {
                        "design": design,
                        "mode": mode,
                        "best_final_ap_descriptive": float(part.final_ap.max()),
                        "worst_final_ap_descriptive": float(part.final_ap.min()),
                        "mean_client_ap_dispersion": float(part.client_ap_std.mean()),
                    }
                )
        dp = frame[
            (frame.design == design) & (frame["mode"] == "dp") & (frame.noise_multiplier == 2)
        ]
        joint = frame[
            (frame.design == design)
            & (frame["mode"] == "dp_secagg")
            & (frame.noise_multiplier == 2)
        ]
        if len(dp) and len(joint):
            comparisons.append(
                {
                    "design": design,
                    "mode": "matched_dp_vs_dp_secagg",
                    "dp_secagg_minus_dp_ap": float(joint.iloc[0].final_ap - dp.iloc[0].final_ap),
                    "wall_clock_overhead_ratio": float(
                        joint.iloc[0].wall_seconds / dp.iloc[0].wall_seconds
                    ),
                    "epsilon_difference": float(joint.iloc[0].epsilon - dp.iloc[0].epsilon),
                }
            )
    for mode in ("baseline", "dp", "secagg", "dp_secagg"):
        noises = sorted(frame[frame["mode"] == mode].noise_multiplier.unique())
        for noise in noises:
            iid = frame[
                (frame.design == "IID_LIKE")
                & (frame["mode"] == mode)
                & (frame.noise_multiplier == noise)
            ]
            non_iid = frame[
                (frame.design == "NON_IID_TEMPORAL_CATEGORY")
                & (frame["mode"] == mode)
                & (frame.noise_multiplier == noise)
            ]
            if len(iid) and len(non_iid):
                comparisons.append(
                    {
                        "design": "NON_IID_MINUS_IID",
                        "mode": mode,
                        "noise_multiplier": noise,
                        "final_ap_gap": float(non_iid.iloc[0].final_ap - iid.iloc[0].final_ap),
                        "client_ap_dispersion_gap": float(
                            non_iid.iloc[0].client_ap_std - iid.iloc[0].client_ap_std
                        ),
                        "worst_supported_client_ap_gap": float(
                            non_iid.iloc[0].worst_supported_client_ap
                            - iid.iloc[0].worst_supported_client_ap
                        ),
                    }
                )
    write_table(artifact, "federated_runs.parquet", rows)
    write_table(artifact, "federated_rounds.parquet", rounds)
    write_table(artifact, "federated_comparisons.parquet", comparisons)
    return {
        "label": "OPERATIONAL_WHAT_IF",
        "runs": rows,
        "rounds": rounds,
        "comparisons": comparisons,
        "wire_byte_limitation": "complete SecAgg wire-byte overhead unavailable",
    }


def label_delay(artifact: Path) -> list[dict[str, Any]]:
    rows = [
        {
            "label": "SCENARIO_ONLY_LABEL_DELAY",
            "lag_days": lag,
            "available_before_maturity": "input_drift|missingness|score_drift|review_rate",
            "requires_matured_labels": "AP|AUC|Brier|ECE|calibration|capture|precision|FP_FN",
            "empirical_delay_claim": False,
        }
        for lag in (1, 3, 7, 14, 30)
    ]
    write_table(artifact, "label_delay_scenarios.parquet", rows)
    return rows


def monitoring_alerts(
    monitoring_rows: list[dict[str, Any]],
    data_rows: list[dict[str, Any]],
    health_rows: list[dict[str, Any]],
    artifact: Path,
    alert_thresholds: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    for row in monitoring_rows:
        alerts.append(
            alert_row(
                "SCORE",
                str(row["model"]),
                int(row["window"]),
                "score_psi",
                float(row["score_psi"]),
                alert_thresholds,
            )
        )
    frame = pd.DataFrame(data_rows)
    for _, row in frame.iterrows():
        if pd.notna(row.get("p10_normalized_shift")):
            value = max(
                abs(float(row["p10_normalized_shift"])),
                abs(float(row["p50_normalized_shift"])),
                abs(float(row["p90_normalized_shift"])),
            )
            alerts.append(
                alert_row(
                    "DATA",
                    str(row["feature"]),
                    int(row["window"]),
                    "numeric_quantile_normalized_shift",
                    value,
                    alert_thresholds,
                )
            )
    for row in health_rows:
        feature = str(row["feature"])
        alerts.append(
            alert_row(
                "DATA_CONTRACT",
                feature,
                None,
                "missingness_absolute_change",
                float(row["missingness_absolute_change"]),
                alert_thresholds,
            )
        )
        if row.get("unseen_category_rate") is not None:
            alerts.append(
                alert_row(
                    "DATA_CONTRACT",
                    feature,
                    None,
                    "unseen_category_rate",
                    float(row["unseen_category_rate"]),
                    alert_thresholds,
                )
            )
        if row.get("development_range_violation_rate") is not None:
            alerts.append(
                alert_row(
                    "DATA_CONTRACT",
                    feature,
                    None,
                    "development_range_violation_rate",
                    float(row["development_range_violation_rate"]),
                    alert_thresholds,
                )
            )
    alerts.extend(
        {
            "domain": "DATA_CONTRACT",
            "subject": row["feature"],
            "window": None,
            "metric": "aggregate_feature_health",
            "value": None,
            "alert_level": row["alert_level"],
            "watch_threshold": None,
            "investigate_threshold": None,
            "escalate_threshold": None,
            "threshold_source": row["alert_threshold_source"],
        }
        for row in health_rows
    )
    write_table(artifact, "monitoring_alerts.parquet", alerts)
    return alerts


def data_quality_contract(data: dict[str, Any], artifact: Path) -> dict[str, Any]:
    score_rows = {model: len(score) for model, score in data["scores"].items()}
    contract = {
        "status": "PASS_WITH_DIAGNOSTIC_ALERTS_REVIEW_REQUIRED",
        "schema": {
            "required_raw_features": list(EDGE_FEATURES),
            "present": all(feature in data["raw"].columns for feature in EDGE_FEATURES),
        },
        "feature_order": {
            "expected": list(EDGE_FEATURES),
            "encoded_width": int(data["encoded"].shape[1]),
            "matches": int(data["encoded"].shape[1]) == len(EDGE_FEATURES),
        },
        "row_alignment": {
            "labels": len(data["labels"]),
            "scores": score_rows,
            "all_match": all(value == len(data["labels"]) for value in score_rows.values()),
        },
        "nonfinite": {
            "encoded_count": int((~np.isfinite(data["encoded"])).sum()),
            "score_counts": {
                model: int((~np.isfinite(score)).sum()) for model, score in data["scores"].items()
            },
        },
        "checks": [
            "schema",
            "feature_order",
            "missingness",
            "nonfinite_values",
            "development_range_violations",
            "unseen_categories",
            "major_quantile_shifts",
            "score_distribution_shifts",
        ],
        "alert_taxonomy": ["INFO", "WATCH", "INVESTIGATE", "ESCALATE"],
        "threshold_boundary": "internal diagnostic thresholds; not Apple or industry standards",
    }
    write_json(artifact / "DATA_QUALITY_CONTRACT.json", contract)
    return contract


def figures(results: dict[str, Any], report: Path) -> None:
    target = report / "figures"
    target.mkdir(parents=True, exist_ok=True)
    bands = pd.DataFrame(results["ranking"]["risk_bands"])
    for kind, field, title, name in (
        ("decile", "cumulative_fraud_capture", "Cumulative fraud capture", "cumulative_gain.png"),
        ("decile", "cumulative_lift", "Cumulative lift", "lift_curve.png"),
    ):
        fig, axis = plt.subplots(figsize=(8, 5))
        for model in MODELS:
            part = bands[(bands.model == model) & (bands.band_scheme == kind)]
            axis.plot(part.cumulative_population_fraction, part[field], marker="o", label=model)
        axis.set(xlabel="Reviewed population fraction", ylabel=title, title=title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(target / name, dpi=150)
        plt.close(fig)
    monitoring = pd.DataFrame(results["monitoring"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for model in MODELS:
        part = monitoring[monitoring.model == model]
        axes[0].plot(part.window, part.average_precision, marker="o", label=model)
        axes[1].plot(part.window, part.score_psi, marker="o", label=model)
    axes[0].set(ylabel="AP", title="Rolling quality (descriptive post-hoc)")
    axes[1].set(xlabel="Temporal window", ylabel="Score PSI", title="Rolling score drift")
    for axis in axes:
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(target / "rolling_monitoring.png", dpi=150)
    plt.close(fig)


def main() -> dict[str, Any]:
    repo = Path(os.environ.get("DEVICEGUARD_REPO", Path.cwd())).resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    artifact = repo / "artifacts/v7_ops"
    report = repo / "reports/v7_ops"
    freeze = json.loads((repo / "configs/v7_ops/OPERATIONS_FREEZE.json").read_text())
    alert_thresholds = freeze["data_quality_alerts"]
    artifact.mkdir(parents=True, exist_ok=True)
    data = load_internal(repo, runtime)
    health, high_drift = feature_health(data, artifact, alert_thresholds)
    monitoring_rows = monitoring(data, artifact)
    rolling_data_rows = rolling_data_monitoring(data, artifact)
    result = {
        "status": "PASS_POSTHOC_OPERATIONAL_DEEPDIVE",
        "base": "v7-wallet-privacy-deployment-diagnostics-validated",
        "model_retrained": False,
        "recalibrated": False,
        "canonical_predictions_regenerated": False,
        "ensemble_evaluated": False,
        "ranking": ranking_and_capacity(data, artifact),
        "temporal_stability": temporal_stability(data, artifact),
        "feature_health": health,
        "data_quality_contract": data_quality_contract(data, artifact),
        "failure_forensics": failure_forensics(data, high_drift, artifact),
        "attribution": attribution(data, runtime, high_drift, health, artifact),
        "monitoring": monitoring_rows,
        "rolling_data_monitoring": rolling_data_rows,
        "monitoring_alerts": monitoring_alerts(
            monitoring_rows, rolling_data_rows, health, artifact, alert_thresholds
        ),
        "calibration": calibration_slices(data, artifact),
        "champion_challenger": champion_challenger(data, artifact),
        "cost_sensitivity": cost_sensitivity(data, artifact),
        "mix_shift": mix_shift(data, artifact),
        "external": external_analysis(repo, runtime, artifact),
        "federated": federated_analysis(runtime, artifact),
        "label_delay": label_delay(artifact),
        "claim_classes": [
            "DESCRIPTIVE_POSTHOC",
            "EXPLORATORY_POSTHOC",
            "OPERATIONAL_WHAT_IF",
            "SCENARIO_ONLY_NOT_REAL_DOLLARS",
            "SCENARIO_ONLY_LABEL_DELAY",
            "EXTERNAL_PUBLIC_METHOD_VALIDATION_POSTHOC",
            "FUTURE_HYPOTHESIS",
        ],
    }
    write_json(artifact / "OPERATIONS_RESULTS.json", result)
    figures(result, report)
    return result
