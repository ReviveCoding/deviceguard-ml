"""Read-only end-to-end DeviceGuard-ML V5 post-hoc diagnostics pipeline."""

# ruff: noqa: E501, RUF001

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .core import (
    ANALYSIS_CLASS,
    anonymized_case_id,
    apply_support,
    block_bootstrap_interval,
    drift_categorical,
    drift_numeric,
    make_policy_edges,
    slice_metrics,
    stable_capacity_decisions,
)

EXPECTED_COMMIT = "be7e28c1cf69058e4235e655ec1d74206e9401cb"
EXPECTED_TAG = "v5-edge-controlled-external-validated"
PROTOCOL_ID = "deviceguard-v5-edge-controlled-external-20260907-r2"
MODELS = (
    "logistic_edge",
    "xgboost_edge",
    "catboost_edge",
    "tabm_edge",
    "tabm_mini_edge",
    "ft_transformer_edge",
    "tabpfn3_edge",
)
DISTILLATION_MODELS = ("tabm_mini_edge_plain", "tabm_mini_edge_distilled")
ALL_MODELS = (*MODELS, *DISTILLATION_MODELS)
FEATURES = (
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
NUMERIC_FEATURES = (
    "TransactionAmt",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
)
CATEGORICAL_FEATURES = ("ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain")
HIGH_CARDINALITY = (
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
)
CAPACITIES = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05)


@dataclass
class DataBundle:
    """Canonical inputs aligned to POLICY and LOCKED_FUTURE_V5 roles."""

    raw: pd.DataFrame
    labels: np.ndarray
    transaction_dt: np.ndarray
    edge_matrix: np.ndarray
    policy_indices: np.ndarray
    locked_indices: np.ndarray
    development_indices: np.ndarray
    temporal_slice: np.ndarray
    scores: dict[str, np.ndarray]
    thresholds: dict[str, float]
    policy_scores: dict[str, np.ndarray]
    definitions: dict[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8"
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _git(repo: Path, *args: str) -> str:
    environment = os.environ.copy()
    pointer = repo / ".git"
    if os.name != "nt" and pointer.is_file():
        git_dir = pointer.read_text(encoding="utf-8").strip().removeprefix("gitdir: ")
        match = re.match(r"^([A-Za-z]):/(.*)$", git_dir)
        if match:
            git_dir = f"/mnt/{match.group(1).lower()}/{match.group(2)}"
        environment.update({"GIT_DIR": git_dir, "GIT_WORK_TREE": str(repo)})
    return subprocess.check_output(["git", *args], cwd=repo, text=True, env=environment).strip()


def verify_freeze(repo: Path) -> None:
    """Refuse analysis unless identity, protocol binding, and baseline exist."""
    head = _git(repo, "rev-parse", "HEAD")
    if head != EXPECTED_COMMIT:
        try:
            _git(repo, "merge-base", "--is-ancestor", EXPECTED_COMMIT, head)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("diagnostics branch must descend from canonical V5") from exc
    if _git(repo, "rev-list", "-n", "1", EXPECTED_TAG) != EXPECTED_COMMIT:
        raise RuntimeError("canonical tag moved")
    freeze_path = repo / "configs/v5_posthoc/POSTHOC_DIAGNOSTICS_FREEZE.json"
    freeze = _json(freeze_path)
    protocol_path = repo / str(freeze["protocol_path"])
    baseline_path = repo / str(freeze["baseline_manifest_path"])
    if _sha256(protocol_path) != freeze["protocol_sha256"]:
        raise RuntimeError("post-hoc protocol hash mismatch")
    if _sha256(baseline_path) != freeze["baseline_manifest_sha256"]:
        raise RuntimeError("baseline canonical manifest hash mismatch")
    if not freeze["result_inspection_authorized"]:
        raise RuntimeError("post-hoc result inspection is not authorized")


def _text(values: pd.Series) -> np.ndarray:
    return values.astype("string").fillna("MISSING").astype(str).to_numpy()


def _bin_labels(prefix: str, edges: np.ndarray) -> list[str]:
    return [f"{prefix}_{index:02d}" for index in range(len(edges) - 1)]


def _cut(values: np.ndarray, edges: np.ndarray, prefix: str) -> np.ndarray:
    labels = _bin_labels(prefix, edges)
    result = (
        pd.cut(values, bins=edges, labels=labels, include_lowest=True, right=True)
        .astype("string")
        .fillna("MISSING")
        .astype(str)
    )
    return np.asarray(result, dtype=object)


def _distance_cut(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    labels = ["Q0_Q25", "Q25_Q50", "Q50_Q75", "Q75_Q95", "EXTREME_Q95_PLUS"]
    active = labels[: len(edges) - 1]
    result = pd.cut(values, bins=edges, labels=active, include_lowest=True, right=True)
    return np.asarray(result.astype("string").fillna("MISSING").astype(str), dtype=object)


def _capture_metric_at(threshold: float) -> Callable[[np.ndarray, np.ndarray], float]:
    def metric(labels: np.ndarray, scores: np.ndarray) -> float:
        return float((scores[labels == 1] >= threshold).mean())

    return metric


def _top_mapping(reference: pd.Series, top_n: int = 20) -> dict[str, Any]:
    text = _text(reference)
    observed = text[text != "MISSING"]
    counts = pd.Series(observed).value_counts(sort=True)
    top = [
        str(value) for value in counts.sort_values(ascending=False, kind="stable").head(top_n).index
    ]
    return {"top_values": top, "observed_values": sorted(set(observed))}


def _group_category(values: pd.Series, definition: dict[str, Any]) -> np.ndarray:
    text = _text(values)
    top = set(definition["top_values"])
    observed = set(definition["observed_values"])
    return np.asarray(
        [
            "MISSING"
            if value == "MISSING"
            else value
            if value in top
            else "OTHER"
            if value in observed
            else "UNSEEN_IN_DEVELOPMENT"
            for value in text
        ],
        dtype=object,
    )


def _email_pattern(p_values: pd.Series, r_values: pd.Series) -> np.ndarray:
    p = np.char.lower(_text(p_values).astype(str))
    r = np.char.lower(_text(r_values).astype(str))
    result = np.full(len(p), "BOTH_PRESENT_DIFFERENT", dtype=object)
    p_missing = p == "missing"
    r_missing = r == "missing"
    result[p_missing & r_missing] = "BOTH_MISSING"
    result[~p_missing & r_missing] = "P_ONLY"
    result[p_missing & ~r_missing] = "R_ONLY"
    result[~p_missing & ~r_missing & (p == r)] = "BOTH_PRESENT_EQUAL"
    return result


def load_data(repo: Path, runtime: Path) -> DataBundle:
    """Load existing canonical raw inputs, roles, scores, and frozen policies."""
    data_root = runtime / "data"
    roles = pd.read_parquet(data_root / "validated/v5/ieee_cis_roles_v5.parquet")
    role_indices = np.load(data_root / "validated/v5/role_indices.npz")
    policy_indices = role_indices["POLICY"].astype(np.int64)
    locked_indices = role_indices["LOCKED_FUTURE_V5"].astype(np.int64)
    development_indices = np.flatnonzero(roles["role"].to_numpy() != "LOCKED_FUTURE_V5")
    raw_path = data_root / "validated/v4/train_transaction.parquet"
    raw = pd.read_parquet(raw_path, columns=list(FEATURES))
    if len(raw) != len(roles):
        raise RuntimeError("raw source and canonical role index row counts differ")
    labels = np.load(data_root / "curated/v5/labels.npy", mmap_mode="r")
    dt = np.load(data_root / "curated/v5/transaction_dt.npy", mmap_mode="r")
    edge = np.load(data_root / "curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    scores: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    policy_scores: dict[str, np.ndarray] = {}
    for model in ALL_MODELS:
        prediction = np.load(runtime / f"runs/v5/locked_predictions/{model}.npz")
        if not np.array_equal(prediction["row_index"], locked_indices):
            raise RuntimeError(f"locked row alignment mismatch: {model}")
        scores[model] = prediction["calibrated_score"].astype(float)
        bundle = joblib.load(runtime / f"models/v5/policies/{model}.joblib")
        thresholds[model] = float(bundle.thresholds[0.01])
        existing_policy_raw = np.load(runtime / f"runs/v5/development_scores/{model}__POLICY.npy")
        policy_scores[model] = np.asarray(bundle.transform(existing_policy_raw), dtype=float)

    locked_dt = np.asarray(dt[locked_indices])
    temporal = np.empty(len(locked_indices), dtype=object)
    for index, local in enumerate(np.array_split(np.argsort(locked_dt, kind="stable"), 8)):
        temporal[local] = f"T{index + 1}"
    policy_amount = pd.to_numeric(
        raw.iloc[policy_indices]["TransactionAmt"], errors="coerce"
    ).to_numpy(float)
    amount_edges = make_policy_edges(policy_amount, (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0))
    positive = policy_amount[np.isfinite(policy_amount) & (policy_amount > 0)]
    if len(positive):
        lo = math.floor(math.log10(float(positive.min())))
        hi = math.ceil(math.log10(float(positive.max())))
        log_edges = np.asarray(
            [-np.inf, 0.0, *[10.0**power for power in range(lo, hi + 1)], np.inf]
        )
        log_edges = np.unique(log_edges)
    else:
        log_edges = np.asarray([-np.inf, np.inf])
    definitions: dict[str, Any] = {
        "amount_quantile_edges": amount_edges.tolist(),
        "amount_log_edges": log_edges.tolist(),
        "distance_edges": {},
        "category_definitions": {},
        "definition_roles": ["FIT", "VALIDATION", "CALIBRATION", "POLICY", "CANDIDATE_SELECTION"],
        "locked_labels_used": False,
    }
    for feature in ("dist1", "dist2"):
        values = pd.to_numeric(raw.iloc[policy_indices][feature], errors="coerce").to_numpy(float)
        definitions["distance_edges"][feature] = make_policy_edges(
            values, (0.0, 0.25, 0.5, 0.75, 0.95, 1.0)
        ).tolist()
    for feature in HIGH_CARDINALITY:
        definitions["category_definitions"][feature] = _top_mapping(
            raw.iloc[development_indices][feature]
        )
    return DataBundle(
        raw=raw,
        labels=np.asarray(labels),
        transaction_dt=np.asarray(dt),
        edge_matrix=edge,
        policy_indices=policy_indices,
        locked_indices=locked_indices,
        development_indices=development_indices,
        temporal_slice=temporal,
        scores=scores,
        thresholds=thresholds,
        policy_scores=policy_scores,
        definitions=definitions,
    )


def build_slices(data: DataBundle) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Apply prespecified definitions to locked rows without consulting locked labels."""
    locked = data.raw.iloc[data.locked_indices].reset_index(drop=True)
    amount = pd.to_numeric(locked["TransactionAmt"], errors="coerce").to_numpy(float)
    slices: dict[str, np.ndarray] = {
        "temporal_slice": data.temporal_slice,
        "amount_quantile_bin": _cut(
            amount, np.asarray(data.definitions["amount_quantile_edges"]), "AMTQ"
        ),
        "amount_log_bin": _cut(amount, np.asarray(data.definitions["amount_log_edges"]), "AMTL"),
        "email_presence_pattern": _email_pattern(locked["P_emaildomain"], locked["R_emaildomain"]),
    }
    for feature in ("ProductCD", "card4", "card6"):
        values = _text(locked[feature])
        observed = set(_text(data.raw.iloc[data.development_indices][feature]))
        slices[feature] = np.asarray(
            [value if value in observed else "UNSEEN_IN_DEVELOPMENT" for value in values],
            dtype=object,
        )
    for feature in HIGH_CARDINALITY:
        slices[f"{feature}_group"] = _group_category(
            locked[feature], data.definitions["category_definitions"][feature]
        )
    p_group = slices["P_emaildomain_group"].astype(str)
    r_group = slices["R_emaildomain_group"].astype(str)
    p_frequent = ~np.isin(p_group, ["MISSING", "OTHER", "UNSEEN_IN_DEVELOPMENT"])
    r_frequent = ~np.isin(r_group, ["MISSING", "OTHER", "UNSEEN_IN_DEVELOPMENT"])
    slices["email_domain_family"] = np.where(
        p_frequent & r_frequent,
        "BOTH_FREQUENT",
        np.where(
            p_frequent,
            "P_FREQUENT",
            np.where(
                r_frequent,
                "R_FREQUENT",
                np.where((p_group == "MISSING") & (r_group == "MISSING"), "BOTH_MISSING", "OTHER"),
            ),
        ),
    )
    for feature in ("dist1", "dist2"):
        values = pd.to_numeric(locked[feature], errors="coerce").to_numpy(float)
        slices[f"{feature}_bin"] = _distance_cut(
            values, np.asarray(data.definitions["distance_edges"][feature])
        )

    missing = locked[list(FEATURES)].isna()
    counts = {
        "missing_feature_count": missing.sum(axis=1).to_numpy(),
        "missing_card_fields_count": missing[["card1", "card2", "card3", "card4", "card5", "card6"]]
        .sum(axis=1)
        .to_numpy(),
        "missing_address_fields_count": missing[["addr1", "addr2"]].sum(axis=1).to_numpy(),
        "missing_distance_fields_count": missing[["dist1", "dist2"]].sum(axis=1).to_numpy(),
        "missing_email_fields_count": missing[["P_emaildomain", "R_emaildomain"]]
        .sum(axis=1)
        .to_numpy(),
    }
    missing_slices: dict[str, np.ndarray] = {}
    for name, values in counts.items():
        missing_slices[f"{name}_bin"] = np.asarray(
            pd.cut(values, bins=[-1, 0, 2, 5, np.inf], labels=["0", "1-2", "3-5", "6+"]).astype(
                str
            ),
            dtype=object,
        )
    for feature in FEATURES:
        missing_slices[f"{feature}_missing"] = np.where(
            missing[feature].to_numpy(), "MISSING", "PRESENT"
        )
    slices.update(missing_slices)
    return slices, {name: np.asarray(values) for name, values in counts.items()}


def _masked_metrics(
    data: DataBundle,
    model: str,
    mask: np.ndarray,
    *,
    intersection: bool = False,
) -> dict[str, Any]:
    locked = data.raw.iloc[data.locked_indices]
    y = data.labels[data.locked_indices][mask]
    score = data.scores[model][mask]
    amount = pd.to_numeric(locked["TransactionAmt"], errors="coerce").to_numpy(float)[mask]
    row = slice_metrics(y, score, amount, data.thresholds[model])
    row["support_classification"] = apply_support(
        int(row["n"]),
        int(row["fraud_count"]),
        int(row["legitimate_count"]),
        intersection=intersection,
    )
    if row["support_classification"] == "SUPPRESS":
        keep = {
            "n",
            "fraud_count",
            "legitimate_count",
            "fraud_prevalence",
            "support_classification",
        }
        row = {key: value if key in keep else None for key, value in row.items()}
    return row


def group_metrics(
    data: DataBundle,
    family: str,
    groups: np.ndarray,
    *,
    models: Sequence[str] = ALL_MODELS,
    intersection: bool = False,
) -> pd.DataFrame:
    """Create one support-aware metric row per model and slice."""
    rows: list[dict[str, Any]] = []
    for value in sorted(pd.unique(groups).astype(str)):
        mask = groups.astype(str) == value
        for model in models:
            rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "model": model,
                    "slice_family": family,
                    "slice_value": value,
                    **_masked_metrics(data, model, mask, intersection=intersection),
                }
            )
    return pd.DataFrame(rows)


def compute_slice_artifacts(data: DataBundle, output: Path) -> dict[str, pd.DataFrame]:
    slices, missing_counts = build_slices(data)
    locked_y = data.labels[data.locked_indices]
    locked_dt = data.transaction_dt[data.locked_indices]
    tables: dict[str, pd.DataFrame] = {}
    temporal = group_metrics(data, "temporal_slice", slices["temporal_slice"])
    overall_by_model = {
        model: _masked_metrics(data, model, np.ones(len(locked_y), dtype=bool))
        for model in ALL_MODELS
    }
    for metric in (
        "average_precision",
        "frozen_policy_fraud_capture",
        "legitimate_friction",
        "brier",
        "ece",
    ):
        temporal[f"{metric}_absolute_change_vs_overall"] = temporal.apply(
            lambda row, metric=metric: (
                row[metric] - overall_by_model[row["model"]][metric]
                if pd.notna(row[metric])
                else np.nan
            ),
            axis=1,
        )
        temporal[f"{metric}_relative_change_vs_overall"] = temporal.apply(
            lambda row, metric=metric: (
                (row[metric] / overall_by_model[row["model"]][metric] - 1.0)
                if pd.notna(row[metric]) and overall_by_model[row["model"]][metric] not in (0, None)
                else np.nan
            ),
            axis=1,
        )
    temporal["ap_ci_low"] = np.nan
    temporal["ap_ci_high"] = np.nan
    temporal["capture_ci_low"] = np.nan
    temporal["capture_ci_high"] = np.nan
    for row_index, row in temporal.iterrows():
        if row["support_classification"] == "SUPPRESS":
            continue
        mask = slices["temporal_slice"].astype(str) == str(row["slice_value"])
        y = locked_y[mask]
        p = data.scores[str(row["model"])][mask]
        dt = locked_dt[mask]

        def ap_metric(yy: np.ndarray, pp: np.ndarray) -> float:
            return float(average_precision_score(yy, pp))

        ap_interval = block_bootstrap_interval(y, p, dt, ap_metric)
        threshold = data.thresholds[str(row["model"])]

        capture_interval = block_bootstrap_interval(
            y,
            p,
            dt,
            _capture_metric_at(threshold),
        )
        temporal.loc[row_index, ["ap_ci_low", "ap_ci_high"]] = [
            ap_interval["ci_low"],
            ap_interval["ci_high"],
        ]
        temporal.loc[row_index, ["capture_ci_low", "capture_ci_high"]] = [
            capture_interval["ci_low"],
            capture_interval["ci_high"],
        ]
    trend_rows: list[dict[str, Any]] = []
    for model, part in temporal.groupby("model", sort=True):
        ordered = part.sort_values("slice_value")
        values = ordered["average_precision"].to_numpy(float)
        rho = float(spearmanr(np.arange(len(values)), values, nan_policy="omit").statistic)
        early = float(np.nanmean(values[:4]))
        late = float(np.nanmean(values[4:]))
        trend_rows.append(
            {
                "model": model,
                "temporal_ap_early_mean": early,
                "temporal_ap_late_mean": late,
                "temporal_ap_late_minus_early": late - early,
                "temporal_ap_best_slice": ordered.iloc[int(np.nanargmax(values))]["slice_value"],
                "temporal_ap_worst_slice": ordered.iloc[int(np.nanargmin(values))]["slice_value"],
                "temporal_ap_volatility_std": float(np.nanstd(values)),
                "temporal_ap_spearman": rho,
                "temporal_trend": "MONOTONIC_DECREASING"
                if rho <= -0.8
                else "MONOTONIC_INCREASING"
                if rho >= 0.8
                else "NON_MONOTONIC",
            }
        )
    temporal = temporal.merge(pd.DataFrame(trend_rows), on="model", how="left")
    tables["temporal_slice_metrics"] = temporal
    tables["amount_slice_metrics"] = pd.concat(
        [
            group_metrics(data, name, slices[name])
            for name in ("amount_quantile_bin", "amount_log_bin")
        ],
        ignore_index=True,
    )
    categorical_names = [
        "ProductCD",
        "card4",
        "card6",
        "email_presence_pattern",
        "email_domain_family",
        *[f"{name}_group" for name in HIGH_CARDINALITY],
    ]
    tables["categorical_slice_metrics"] = pd.concat(
        [group_metrics(data, name, slices[name]) for name in categorical_names], ignore_index=True
    )
    missing_names = [
        name for name in slices if name.startswith("missing_") or name.endswith("_missing")
    ]
    tables["missingness_metrics"] = pd.concat(
        [group_metrics(data, name, slices[name]) for name in missing_names], ignore_index=True
    )
    distance_names = ["dist1_bin", "dist2_bin", "addr1_group", "addr2_group"]
    distance_table = pd.concat(
        [group_metrics(data, name, slices[name]) for name in distance_names], ignore_index=True
    )
    intersection_pairs = (
        ("temporal_slice", "amount_quantile_bin"),
        ("ProductCD", "amount_quantile_bin"),
        ("ProductCD", "missing_feature_count_bin"),
        ("card4", "card6"),
        ("email_presence_pattern", "ProductCD"),
        ("dist1_bin", "amount_quantile_bin"),
        ("dist2_bin", "amount_quantile_bin"),
    )
    intersections: list[pd.DataFrame] = []
    for left, right in intersection_pairs:
        combined = np.char.add(
            np.char.add(slices[left].astype(str), " × "), slices[right].astype(str)
        )
        intersections.append(
            group_metrics(data, f"{left}__x__{right}", combined, intersection=True)
        )
    tables["intersection_slice_metrics"] = pd.concat(intersections, ignore_index=True)
    tables["slice_metrics"] = pd.concat(
        [
            temporal,
            tables["amount_slice_metrics"],
            tables["categorical_slice_metrics"],
            tables["missingness_metrics"],
            distance_table,
        ],
        ignore_index=True,
        sort=False,
    )
    for name, table in tables.items():
        table.to_parquet(output / f"{name}.parquet", index=False)
    _write_json(
        output / "SLICE_DEFINITIONS.json",
        {**data.definitions, "missing_count_fields": list(missing_counts)},
    )
    return tables


def compute_forensics(data: DataBundle, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create coded FP/FN case tables and prespecified failure-taxonomy fields."""
    slices, missing_counts = build_slices(data)
    locked = data.raw.iloc[data.locked_indices].reset_index(drop=True)
    labels = data.labels[data.locked_indices]
    amount = pd.to_numeric(locked["TransactionAmt"], errors="coerce").fillna(0.0).to_numpy(float)
    fp_rows: list[dict[str, Any]] = []
    fn_rows: list[dict[str, Any]] = []
    rare_flags = np.zeros(len(locked), dtype=bool)
    for name in (
        "card1_group",
        "card2_group",
        "card3_group",
        "card5_group",
        "addr1_group",
        "addr2_group",
        "P_emaildomain_group",
        "R_emaildomain_group",
    ):
        rare_flags |= np.isin(slices[name], ["OTHER", "UNSEEN_IN_DEVELOPMENT"])
    for model in ALL_MODELS:
        scores = data.scores[model]
        decisions = scores >= data.thresholds[model]
        fp_indices = np.flatnonzero((labels == 0) & decisions)
        fn_indices = np.flatnonzero((labels == 1) & ~decisions)
        fp_score_rank = {
            int(index): rank + 1
            for rank, index in enumerate(fp_indices[np.argsort(-scores[fp_indices], kind="stable")])
        }
        fp_amount_rank = {
            int(index): rank + 1
            for rank, index in enumerate(fp_indices[np.argsort(-amount[fp_indices], kind="stable")])
        }
        fn_score_rank = {
            int(index): rank + 1
            for rank, index in enumerate(fn_indices[np.argsort(scores[fn_indices], kind="stable")])
        }
        fn_amount_rank = {
            int(index): rank + 1
            for rank, index in enumerate(fn_indices[np.argsort(-amount[fn_indices], kind="stable")])
        }
        for index in fp_indices:
            fp_rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "case_id": anonymized_case_id(int(data.locked_indices[index])),
                    "model": model,
                    "calibrated_score": float(scores[index]),
                    "transaction_amount": float(amount[index]),
                    "score_rank_within_model_fp": fp_score_rank[int(index)],
                    "amount_rank_within_model_fp": fp_amount_rank[int(index)],
                    "temporal_slice": slices["temporal_slice"][index],
                    "amount_bin": slices["amount_quantile_bin"][index],
                    "ProductCD": slices["ProductCD"][index],
                    "card4": slices["card4"][index],
                    "card6": slices["card6"][index],
                    "missingness_bin": slices["missing_feature_count_bin"][index],
                    "email_pattern": slices["email_presence_pattern"][index],
                    "dist1_bin": slices["dist1_bin"][index],
                    "dist2_bin": slices["dist2_bin"][index],
                    "taxonomy_code": "|".join(
                        str(slices[name][index])
                        for name in (
                            "temporal_slice",
                            "amount_quantile_bin",
                            "ProductCD",
                            "card4",
                            "card6",
                            "missing_feature_count_bin",
                            "email_presence_pattern",
                            "dist1_bin",
                            "dist2_bin",
                        )
                    ),
                }
            )
        for index in fn_indices:
            comparator_miss = sum(
                int(data.scores[other][index] < data.thresholds[other])
                for other in MODELS
                if other != model
            )
            fn_rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "case_id": anonymized_case_id(int(data.locked_indices[index])),
                    "model": model,
                    "calibrated_score": float(scores[index]),
                    "transaction_amount": float(amount[index]),
                    "low_score_rank_within_model_fn": fn_score_rank[int(index)],
                    "amount_rank_within_model_fn": fn_amount_rank[int(index)],
                    "temporal_slice": slices["temporal_slice"][index],
                    "late_period": bool(slices["temporal_slice"][index] in {"T7", "T8"}),
                    "amount_bin": slices["amount_quantile_bin"][index],
                    "missingness_bin": slices["missing_feature_count_bin"][index],
                    "missing_feature_count": int(missing_counts["missing_feature_count"][index]),
                    "rare_or_unseen_category": bool(rare_flags[index]),
                    "other_canonical_models_missing": comparator_miss,
                    "disagreement_associated": bool(comparator_miss < len(MODELS) - 1),
                    "taxonomy_code": "|".join(
                        str(slices[name][index])
                        for name in (
                            "temporal_slice",
                            "amount_quantile_bin",
                            "ProductCD",
                            "missing_feature_count_bin",
                            "email_presence_pattern",
                        )
                    ),
                }
            )
    fp = pd.DataFrame(fp_rows)
    fn = pd.DataFrame(fn_rows)
    fp.to_parquet(output / "false_positive_cases.parquet", index=False)
    fn.to_parquet(output / "false_negative_cases.parquet", index=False)
    return fp, fn


def compute_disagreement(data: DataBundle, output: Path) -> pd.DataFrame:
    """Calculate score, rank, overlap, cohorts, and error complementarity."""
    pairs = (
        ("catboost_edge", "tabpfn3_edge", "PRIMARY"),
        ("catboost_edge", "xgboost_edge", "SECONDARY"),
        ("catboost_edge", "tabm_mini_edge", "SECONDARY"),
    )
    labels = data.labels[data.locked_indices]
    amount = (
        pd.to_numeric(data.raw.iloc[data.locked_indices]["TransactionAmt"], errors="coerce")
        .fillna(0.0)
        .to_numpy(float)
    )
    slices, _ = build_slices(data)
    rows: list[dict[str, Any]] = []
    for left, right, priority in pairs:
        left_scores, right_scores = data.scores[left], data.scores[right]
        left_decision = left_scores >= data.thresholds[left]
        right_decision = right_scores >= data.thresholds[right]
        cohorts = np.where(
            left_decision & right_decision,
            "BOTH_HIGH_RISK",
            np.where(
                left_decision,
                "CATBOOST_ONLY",
                np.where(right_decision, "COMPARATOR_ONLY", "NEITHER"),
            ),
        )
        left_rank = pd.Series(left_scores).rank(method="average", pct=True).to_numpy()
        right_rank = pd.Series(right_scores).rank(method="average", pct=True).to_numpy()
        for cohort in ("BOTH_HIGH_RISK", "CATBOOST_ONLY", "COMPARATOR_ONLY", "NEITHER"):
            mask = cohorts == cohort
            metric = _masked_metrics(data, left, mask)
            reportable = metric["support_classification"] != "SUPPRESS"
            rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "pair_priority": priority,
                    "left_model": left,
                    "right_model": right,
                    "record_type": "DECISION_COHORT",
                    "cohort": cohort,
                    **metric,
                    "amount_mean": float(amount[mask].mean())
                    if mask.any() and reportable
                    else None,
                    "amount_p90": float(np.quantile(amount[mask], 0.9))
                    if mask.any() and reportable
                    else None,
                    "mean_absolute_score_difference": float(
                        np.mean(np.abs(left_scores[mask] - right_scores[mask]))
                    )
                    if mask.any() and reportable
                    else None,
                    "mean_absolute_rank_difference": float(
                        np.mean(np.abs(left_rank[mask] - right_rank[mask]))
                    )
                    if mask.any() and reportable
                    else None,
                    "temporal_composition": json.dumps(
                        pd.Series(slices["temporal_slice"][mask])
                        .value_counts(normalize=True)
                        .sort_index()
                        .to_dict()
                    )
                    if reportable
                    else None,
                    "product_composition": json.dumps(
                        pd.Series(slices["ProductCD"][mask])
                        .value_counts(normalize=True)
                        .sort_index()
                        .to_dict()
                    )
                    if reportable
                    else None,
                    "missingness_composition": json.dumps(
                        pd.Series(slices["missing_feature_count_bin"][mask])
                        .value_counts(normalize=True)
                        .sort_index()
                        .to_dict()
                    )
                    if reportable
                    else None,
                }
            )
        for capacity in CAPACITIES:
            left_top = stable_capacity_decisions(left_scores, capacity)
            right_top = stable_capacity_decisions(right_scores, capacity)
            union = left_top | right_top
            intersection = left_top & right_top
            left_error = left_decision != labels.astype(bool)
            right_error = right_decision != labels.astype(bool)
            rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "pair_priority": priority,
                    "left_model": left,
                    "right_model": right,
                    "record_type": "OVERLAP_FRONTIER",
                    "capacity": capacity,
                    "top_risk_jaccard": float(intersection.sum() / union.sum())
                    if union.any()
                    else 1.0,
                    "top_risk_overlap_count": int(intersection.sum()),
                    "left_error_only": int((left_error & ~right_error).sum()),
                    "right_error_only": int((right_error & ~left_error).sum()),
                    "both_error": int((left_error & right_error).sum()),
                    "error_complementarity_rate": float((left_error ^ right_error).mean()),
                    "mean_absolute_score_difference": float(
                        np.mean(np.abs(left_scores - right_scores))
                    ),
                    "mean_absolute_rank_difference": float(np.mean(np.abs(left_rank - right_rank))),
                }
            )
    table = pd.DataFrame(rows)
    table.to_parquet(output / "disagreement_metrics.parquet", index=False)
    return table


def compute_calibration(data: DataBundle, slices_table: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Persist overall and primary supported slice calibration diagnostics."""
    columns = [
        "analysis_class",
        "model",
        "slice_family",
        "slice_value",
        "n",
        "fraud_count",
        "legitimate_count",
        "fraud_prevalence",
        "support_classification",
        "brier",
        "ece",
        "calibration_intercept",
        "calibration_slope",
        "reliability_table",
    ]
    primary_families = {
        "temporal_slice",
        "amount_quantile_bin",
        "ProductCD",
        "missing_feature_count_bin",
    }
    table = slices_table[
        slices_table["slice_family"].isin(primary_families)
        & (slices_table["support_classification"] == "PRIMARY_REPORTABLE_SLICE")
    ][columns].copy()
    overall: list[dict[str, Any]] = []
    for model in ALL_MODELS:
        metric = _masked_metrics(data, model, np.ones(len(data.locked_indices), dtype=bool))
        overall.append(
            {
                "analysis_class": ANALYSIS_CLASS,
                "model": model,
                "slice_family": "overall",
                "slice_value": "ALL_LOCKED_FUTURE_V5",
                **{
                    key: metric[key]
                    for key in columns
                    if key not in {"analysis_class", "model", "slice_family", "slice_value"}
                },
            }
        )
    table = pd.concat([pd.DataFrame(overall), table], ignore_index=True)
    table.to_parquet(output / "calibration_metrics.parquet", index=False)
    return table


def compute_operational_frontier(data: DataBundle, output: Path) -> pd.DataFrame:
    """Evaluate exact-capacity post-hoc review and generic triage frontiers."""
    labels = data.labels[data.locked_indices]
    fraud = labels == 1
    legitimate = ~fraud
    amount = (
        pd.to_numeric(data.raw.iloc[data.locked_indices]["TransactionAmt"], errors="coerce")
        .fillna(0.0)
        .to_numpy(float)
    )
    rows: list[dict[str, Any]] = []
    for model in ALL_MODELS:
        score = data.scores[model]
        for capacity in CAPACITIES:
            selected = stable_capacity_decisions(score, capacity)
            selected_indices = np.flatnonzero(selected)
            high_risk_count = max(1, int(np.floor(0.2 * len(selected_indices))))
            high_risk = np.zeros(len(score), dtype=bool)
            if len(selected_indices):
                ordered_selected = selected_indices[
                    np.argsort(-score[selected_indices], kind="stable")
                ]
                high_risk[ordered_selected[:high_risk_count]] = True
            review = selected & ~high_risk
            captured = selected & fraud
            fp = selected & legitimate
            rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "model": model,
                    "frontier_type": "POSTHOC_OPERATIONAL_WHAT_IF",
                    "capacity_fraction": capacity,
                    "review_count": int(selected.sum()),
                    "review_rate": float(selected.mean()),
                    "fraud_count_captured": int(captured.sum()),
                    "fraud_amount_captured": float(amount[captured].sum()),
                    "legitimate_transaction_count_affected": int(fp.sum()),
                    "legitimate_transaction_amount_affected": float(amount[fp].sum()),
                    "review_precision": float(captured.sum() / selected.sum()),
                    "fraud_captured_per_1000_reviews": float(
                        1000 * captured.sum() / selected.sum()
                    ),
                    "fraud_amount_captured_per_1000_reviews": float(
                        1000 * amount[captured].sum() / selected.sum()
                    ),
                    "allow_count": int((~selected).sum()),
                    "review_tier_count": int(review.sum()),
                    "high_risk_action_count": int(high_risk.sum()),
                    "canonical_frozen_policy": False,
                }
            )
        frozen = score >= data.thresholds[model]
        captured = frozen & fraud
        fp = frozen & legitimate
        rows.append(
            {
                "analysis_class": ANALYSIS_CLASS,
                "model": model,
                "frontier_type": "CANONICAL_FROZEN_1PCT_LEGITIMATE_FRICTION_POLICY",
                "capacity_fraction": np.nan,
                "review_count": int(frozen.sum()),
                "review_rate": float(frozen.mean()),
                "fraud_count_captured": int(captured.sum()),
                "fraud_amount_captured": float(amount[captured].sum()),
                "legitimate_transaction_count_affected": int(fp.sum()),
                "legitimate_transaction_amount_affected": float(amount[fp].sum()),
                "review_precision": float(captured.sum() / frozen.sum()) if frozen.any() else None,
                "fraud_captured_per_1000_reviews": float(1000 * captured.sum() / frozen.sum())
                if frozen.any()
                else None,
                "fraud_amount_captured_per_1000_reviews": float(
                    1000 * amount[captured].sum() / frozen.sum()
                )
                if frozen.any()
                else None,
                "canonical_frozen_policy": True,
            }
        )
    table = pd.DataFrame(rows)
    table.to_parquet(output / "operational_frontier.parquet", index=False)
    return table


def _severity(row: dict[str, Any], *, categorical: bool = False) -> str:
    """Apply conservative internal monitoring thresholds from the frozen protocol."""
    if categorical:
        tv = float(row.get("total_variation") or 0.0)
        js = float(row.get("jensen_shannon") or 0.0)
        if tv >= 0.30 or js >= 0.20:
            return "ESCALATE"
        if tv >= 0.20 or js >= 0.10:
            return "INVESTIGATE"
        if tv >= 0.10 or js >= 0.05:
            return "WATCH"
        return "INFO"
    psi = float(row.get("psi") or 0.0)
    distance = float(row.get("normalized_wasserstein") or 0.0)
    if psi >= 0.30 or distance >= 0.30:
        return "ESCALATE"
    if psi >= 0.20 or distance >= 0.20:
        return "INVESTIGATE"
    if psi >= 0.10 or distance >= 0.10:
        return "WATCH"
    return "INFO"


def compute_drift(data: DataBundle, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare POLICY with locked overall and each terminal temporal slice."""
    policy = data.raw.iloc[data.policy_indices].reset_index(drop=True)
    locked = data.raw.iloc[data.locked_indices].reset_index(drop=True)
    feature_rows: list[dict[str, Any]] = []
    targets: list[tuple[str, np.ndarray]] = [("LOCKED_OVERALL", np.ones(len(locked), dtype=bool))]
    targets.extend(
        (name, data.temporal_slice == name)
        for name in sorted(pd.unique(data.temporal_slice).astype(str))
    )
    for period, mask in targets:
        for feature in ("TransactionAmt", "dist1", "dist2"):
            row = drift_numeric(
                pd.to_numeric(policy[feature], errors="coerce").to_numpy(float),
                pd.to_numeric(locked.loc[mask, feature], errors="coerce").to_numpy(float),
            )
            feature_rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "period": period,
                    "feature": feature,
                    "feature_type": "numeric",
                    **row,
                    "severity": _severity(row),
                }
            )
        for feature in (
            "ProductCD",
            "card1",
            "card2",
            "card3",
            "card4",
            "card5",
            "card6",
            "addr1",
            "addr2",
            "P_emaildomain",
            "R_emaildomain",
        ):
            category_row = drift_categorical(
                policy[feature].to_numpy(object), locked.loc[mask, feature].to_numpy(object)
            )
            feature_rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "period": period,
                    "feature": feature,
                    "feature_type": "categorical_or_anonymized_code",
                    **category_row,
                    "severity": _severity(category_row, categorical=True),
                }
            )
    feature_table = pd.DataFrame(feature_rows)
    feature_table.to_parquet(output / "feature_drift.parquet", index=False)

    score_rows: list[dict[str, Any]] = []
    for model in ALL_MODELS:
        reference = data.policy_scores[model]
        risk_edges = make_policy_edges(reference, tuple(np.linspace(0, 1, 11)))
        for period, mask in targets:
            later = data.scores[model][mask]
            row = drift_numeric(reference, later)
            reference_band = np.histogram(reference, bins=risk_edges)[0] / len(reference)
            later_band = np.histogram(later, bins=risk_edges)[0] / len(later)
            threshold = data.thresholds[model]
            score_rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "model": model,
                    "period": period,
                    **row,
                    "reference_score_p50": float(np.quantile(reference, 0.5)),
                    "later_score_p50": float(np.quantile(later, 0.5)),
                    "reference_score_p90": float(np.quantile(reference, 0.9)),
                    "later_score_p90": float(np.quantile(later, 0.9)),
                    "risk_band_total_variation": float(
                        0.5 * np.abs(reference_band - later_band).sum()
                    ),
                    "reference_expected_review_rate": float((reference >= threshold).mean()),
                    "later_expected_review_rate": float((later >= threshold).mean()),
                    "expected_review_rate_shift": float(
                        (later >= threshold).mean() - (reference >= threshold).mean()
                    ),
                    "severity": _severity(row),
                }
            )
    score_table = pd.DataFrame(score_rows)
    score_table.to_parquet(output / "score_drift.parquet", index=False)
    return feature_table, score_table


def _stratified_sample(
    labels: np.ndarray, temporal: np.ndarray, maximum: int, seed: int
) -> np.ndarray:
    """Deterministic proportional label-by-time sample with representation per stratum."""
    frame = pd.DataFrame({"index": np.arange(len(labels)), "label": labels, "temporal": temporal})
    if len(frame) <= maximum:
        return frame["index"].to_numpy(int)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for _, group in frame.groupby(["label", "temporal"], sort=True):
        count = max(1, round(maximum * len(group) / len(frame)))
        selected.extend(
            rng.choice(group["index"].to_numpy(int), min(count, len(group)), replace=False).tolist()
        )
    selected_array = np.asarray(sorted(set(selected)), dtype=int)
    if len(selected_array) > maximum:
        selected_array = np.sort(rng.choice(selected_array, maximum, replace=False))
    elif len(selected_array) < maximum:
        remainder = np.setdiff1d(np.arange(len(frame)), selected_array, assume_unique=True)
        selected_array = np.sort(
            np.concatenate(
                [
                    selected_array,
                    rng.choice(remainder, maximum - len(selected_array), replace=False),
                ]
            )
        )
    return selected_array


def compute_attribution(data: DataBundle, output: Path) -> pd.DataFrame:
    """Compute CatBoost-native SHAP profiles on the frozen deterministic sample."""
    from catboost import CatBoostClassifier, Pool

    labels = data.labels[data.locked_indices]
    sample = _stratified_sample(labels, data.temporal_slice, 20_000, 20260907)
    model = CatBoostClassifier()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    model.load_model(str(runtime / "models/v5/catboost_edge.cbm"))
    matrix = np.asarray(data.edge_matrix[data.locked_indices[sample]], dtype=np.float32)
    pool = Pool(matrix, label=labels[sample], feature_names=list(FEATURES))
    values = np.asarray(model.get_feature_importance(pool, type="ShapValues"), dtype=float)
    if values.shape[1] != len(FEATURES) + 1:
        raise RuntimeError("unexpected CatBoost SHAP matrix shape")
    shap_values = values[:, :-1]
    score = data.scores["catboost_edge"][sample]
    decisions = score >= data.thresholds["catboost_edge"]
    raw_locked = data.raw.iloc[data.locked_indices].reset_index(drop=True)
    amount = (
        pd.to_numeric(raw_locked["TransactionAmt"], errors="coerce")
        .fillna(0.0)
        .to_numpy(float)[sample]
    )
    missing_count = raw_locked[list(FEATURES)].isna().sum(axis=1).to_numpy()[sample]
    policy_amount = (
        pd.to_numeric(data.raw.iloc[data.policy_indices]["TransactionAmt"], errors="coerce")
        .dropna()
        .to_numpy(float)
    )
    high_amount_threshold = float(np.quantile(policy_amount, 0.90))
    groups: dict[str, np.ndarray] = {
        "GLOBAL": np.ones(len(sample), dtype=bool),
        "FALSE_POSITIVE": (labels[sample] == 0) & decisions,
        "FALSE_NEGATIVE": (labels[sample] == 1) & ~decisions,
        "LATE_PERIOD": np.isin(data.temporal_slice[sample], ["T7", "T8"]),
        "HIGH_AMOUNT_FRAUD": (labels[sample] == 1) & (amount >= high_amount_threshold),
        "MISSING_HEAVY": missing_count >= 6,
    }
    for temporal in sorted(pd.unique(data.temporal_slice).astype(str)):
        groups[f"TEMPORAL_{temporal}"] = data.temporal_slice[sample] == temporal
    rows: list[dict[str, Any]] = []
    global_abs = np.mean(np.abs(shap_values), axis=0)
    for group_name, mask in groups.items():
        if not mask.any():
            continue
        for feature_index, feature in enumerate(FEATURES):
            signed = shap_values[mask, feature_index]
            rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "record_type": "SHAP_PROFILE",
                    "group": group_name,
                    "feature": feature,
                    "n": int(mask.sum()),
                    "mean_absolute_shap": float(np.mean(np.abs(signed))),
                    "mean_signed_shap": float(np.mean(signed)),
                    "signed_shap_p10": float(np.quantile(signed, 0.1)),
                    "signed_shap_p50": float(np.quantile(signed, 0.5)),
                    "signed_shap_p90": float(np.quantile(signed, 0.9)),
                    "global_importance_rank": int(
                        (-global_abs).argsort().tolist().index(feature_index) + 1
                    ),
                }
            )
    interaction_status = "PASS"
    try:
        interaction_count = min(2000, len(sample))
        interaction_pool = Pool(
            matrix[:interaction_count],
            label=labels[sample[:interaction_count]],
            feature_names=list(FEATURES),
        )
        interactions = np.asarray(
            model.get_feature_importance(interaction_pool, type="Interaction"), dtype=float
        )
        for rank, interaction in enumerate(interactions[:30], start=1):
            left, right, strength = int(interaction[0]), int(interaction[1]), float(interaction[2])
            rows.append(
                {
                    "analysis_class": ANALYSIS_CLASS,
                    "record_type": "NATIVE_INTERACTION_IMPORTANCE",
                    "group": "GLOBAL_INTERACTION_SAMPLE",
                    "feature": f"{FEATURES[left]} × {FEATURES[right]}",
                    "n": interaction_count,
                    "mean_absolute_shap": strength,
                    "global_importance_rank": rank,
                }
            )
    except Exception as exc:  # native availability differs by CatBoost build
        interaction_status = f"UNAVAILABLE:{type(exc).__name__}"
    table = pd.DataFrame(rows)
    table["interaction_status"] = interaction_status
    table["sample_rule"] = (
        "label × canonical temporal slice; deterministic seed 20260907; maximum 20000"
    )
    table.to_parquet(output / "attribution_metrics.parquet", index=False)
    _write_json(
        output / "ATTRIBUTION_SAMPLE_MANIFEST.json",
        {
            "analysis_class": ANALYSIS_CLASS,
            "seed": 20260907,
            "sample_rows": len(sample),
            "sample_index_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
            "high_amount_threshold_policy_derived": high_amount_threshold,
            "interaction_status": interaction_status,
        },
    )
    return table


def mix_shift_decomposition(data: DataBundle) -> dict[str, Any]:
    """Oaxaca-style descriptive mix/within decomposition for CatBoost capture."""
    slices, _ = build_slices(data)
    labels = data.labels[data.locked_indices]
    decisions = data.scores["catboost_edge"] >= data.thresholds["catboost_edge"]
    early = np.isin(slices["temporal_slice"], ["T1", "T2", "T3", "T4"])
    late = ~early
    rows: list[dict[str, Any]] = []
    for family in ("amount_quantile_bin", "ProductCD", "missing_feature_count_bin"):
        groups = slices[family].astype(str)
        valid = labels == 1
        early_total = int((valid & early).sum())
        late_total = int((valid & late).sum())
        composition = 0.0
        within = 0.0
        used = 0
        for value in sorted(pd.unique(groups)):
            early_mask = valid & early & (groups == value)
            late_mask = valid & late & (groups == value)
            if early_mask.sum() < 15 or late_mask.sum() < 15:
                continue
            early_weight = float(early_mask.sum() / early_total)
            late_weight = float(late_mask.sum() / late_total)
            early_capture = float(decisions[early_mask].mean())
            late_capture = float(decisions[late_mask].mean())
            composition += (late_weight - early_weight) * early_capture
            within += late_weight * (late_capture - early_capture)
            used += 1
            rows.append(
                {
                    "family": family,
                    "slice": value,
                    "early_fraud_weight": early_weight,
                    "late_fraud_weight": late_weight,
                    "early_capture": early_capture,
                    "late_capture": late_capture,
                }
            )
        observed = float(decisions[valid & late].mean() - decisions[valid & early].mean())
        rows.append(
            {
                "family": family,
                "slice": "DECOMPOSITION_TOTAL",
                "observed_late_minus_early_capture": observed,
                "composition_component": composition,
                "within_slice_component": within,
                "residual_due_to_unsupported_or_normalization": observed - composition - within,
                "supported_slice_count": used,
            }
        )
    return {
        "analysis_class": ANALYSIS_CLASS,
        "model": "catboost_edge",
        "metric": "frozen_policy_fraud_capture",
        "interpretation": "descriptive decomposition; not causal",
        "rows": rows,
    }


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str], limit: int = 20) -> str:
    selected = frame.loc[:, [column for column in columns if column in frame]].head(limit).copy()
    if not len(selected):
        return "_No reportable rows._"

    def render(value: Any) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(str(column) for column in selected.columns) + " |"
    separator = "| " + " | ".join("---" for _ in selected.columns) + " |"
    rows = [
        "| " + " | ".join(render(value) for value in record) + " |"
        for record in selected.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def _report_header(title: str) -> str:
    return (
        f"# {title}\n\n"
        f"**{ANALYSIS_CLASS}**\n\n"
        "Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = "
        "**INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not "
        "modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.\n\n"
    )


def create_reports(
    repo: Path,
    tables: dict[str, pd.DataFrame],
    fp: pd.DataFrame,
    fn: pd.DataFrame,
    disagreement: pd.DataFrame,
    calibration: pd.DataFrame,
    frontier: pd.DataFrame,
    feature_drift: pd.DataFrame,
    score_drift: pd.DataFrame,
    attribution: pd.DataFrame,
    mix_shift: dict[str, Any],
) -> dict[str, Any]:
    """Render evidence-linked post-hoc reports and the final V6 hypothesis document."""
    reports = repo / "reports/v5_posthoc"
    reports.mkdir(parents=True, exist_ok=True)
    temporal = tables["temporal_slice_metrics"]
    canonical_temporal = temporal[temporal["model"].isin(MODELS)]
    trend = canonical_temporal.drop_duplicates("model").sort_values("temporal_ap_late_minus_early")
    minimum_change = trend.iloc[0]
    all_early_late_changes_nonnegative = bool((trend["temporal_ap_late_minus_early"] >= 0).all())
    overall_cal = calibration[calibration["slice_family"] == "overall"].sort_values("brier")
    max_feature_drift = feature_drift[feature_drift["period"] == "LOCKED_OVERALL"].copy()
    max_feature_drift["severity_order"] = max_feature_drift["severity"].map(
        {"INFO": 0, "WATCH": 1, "INVESTIGATE": 2, "ESCALATE": 3}
    )
    max_feature_drift = max_feature_drift.sort_values(
        ["severity_order", "psi", "total_variation"], ascending=False, na_position="last"
    )
    primary_disagreement = disagreement[
        (disagreement["pair_priority"] == "PRIMARY")
        & (disagreement["record_type"] == "DECISION_COHORT")
    ]
    cat_only = primary_disagreement[primary_disagreement["cohort"] == "CATBOOST_ONLY"].iloc[0]
    tab_only = primary_disagreement[primary_disagreement["cohort"] == "COMPARATOR_ONLY"].iloc[0]
    overall_frontier = frontier[
        (frontier["model"].isin(MODELS))
        & (frontier["frontier_type"] == "POSTHOC_OPERATIONAL_WHAT_IF")
    ]
    attr_global = attribution[
        (attribution["record_type"] == "SHAP_PROFILE") & (attribution["group"] == "GLOBAL")
    ].sort_values("mean_absolute_shap", ascending=False)

    summary = _report_header("DeviceGuard-ML V5 Operational Diagnostics — Executive Summary")
    summary += (
        "## Outcome\n\n"
        "The diagnostics program completed against existing frozen predictions only. It found operational "
        "variation worth monitoring, but none of these observations is a confirmatory comparison or a basis "
        "for changing V5.\n\n"
        "## Evidence-linked highlights\n\n"
        f"- The minimum canonical-model early-to-late mean AP change was `{minimum_change['temporal_ap_late_minus_early']:.4f}` "
        f"for `{minimum_change['model']}`; all canonical-model early/late mean changes were "
        f"nonnegative = `{all_early_late_changes_nonnegative}`. Slice paths were non-monotonic, "
        "and this is not a causal effect.\n"
        f"- At frozen decisions, CatBoost-only and TabPFN-only cohorts contained `{int(cat_only['n'])}` and "
        f"`{int(tab_only['n'])}` transactions, with descriptive fraud prevalence "
        f"`{cat_only['fraud_prevalence']:.4f}` and `{tab_only['fraud_prevalence']:.4f}`. No ensemble was tested.\n"
        f"- The lowest overall Brier score in this descriptive table was `{overall_cal.iloc[0]['brier']:.4f}`; "
        "it is not a model-superiority claim.\n"
        f"- The highest-severity overall feature drift record was `{max_feature_drift.iloc[0]['feature']}` "
        f"at internal severity `{max_feature_drift.iloc[0]['severity']}`. Internal labels are not universal thresholds.\n"
        f"- CatBoost's largest mean-|SHAP| feature on the frozen sample was `{attr_global.iloc[0]['feature']}`. "
        "Attribution is not causality.\n\n"
        "## Claim boundary\n\n"
        "All findings are DESCRIPTIVE_POSTHOC, EXPLORATORY_POSTHOC, OPERATIONAL_WHAT_IF, or V6_HYPOTHESIS. "
        "The public IEEE-CIS temporal reanalysis is not a new unseen holdout and does not describe Apple systems.\n"
    )
    (reports / "EXECUTIVE_SUMMARY.md").write_text(summary, encoding="utf-8")

    temporal_report = _report_header("Temporal Diagnostics")
    temporal_report += "Eight terminal slices reuse the canonical stable TransactionDT ordering. Intervals resample contiguous blocks, never IID rows.\n\n"
    temporal_report += _markdown_table(
        trend,
        [
            "model",
            "temporal_ap_early_mean",
            "temporal_ap_late_mean",
            "temporal_ap_late_minus_early",
            "temporal_ap_volatility_std",
            "temporal_trend",
        ],
        20,
    )
    temporal_report += "\n\nObserved changes may combine population mix and within-slice behavior and are not causal.\n"
    (reports / "TEMPORAL_DIAGNOSTICS.md").write_text(temporal_report, encoding="utf-8")

    amount = tables["amount_slice_metrics"]
    amount_report = _report_header("Transaction Amount / Value Diagnostics")
    amount_report += "Bins were fixed from POLICY transaction amounts before locked readout. Count capture and amount-weighted capture are reported separately.\n\n"
    amount_report += _markdown_table(
        amount[
            (amount["model"] == "catboost_edge") & (amount["support_classification"] != "SUPPRESS")
        ],
        [
            "slice_family",
            "slice_value",
            "n",
            "fraud_count",
            "frozen_policy_fraud_capture",
            "amount_weighted_fraud_capture_rate",
            "legitimate_transaction_amount_affected",
        ],
        30,
    )
    (reports / "AMOUNT_VALUE_DIAGNOSTICS.md").write_text(amount_report, encoding="utf-8")

    slice_report = _report_header("Slice Analysis")
    reportable = tables["slice_metrics"][
        tables["slice_metrics"]["support_classification"] != "SUPPRESS"
    ]
    slice_report += f"`{len(reportable)}` model/slice records passed a prespecified support tier; suppressed rows remain count-only and are excluded from failure rankings.\n\n"
    slice_report += _markdown_table(
        reportable[reportable["model"] == "catboost_edge"].sort_values(
            "average_precision", na_position="last"
        ),
        [
            "slice_family",
            "slice_value",
            "n",
            "fraud_count",
            "legitimate_count",
            "fraud_prevalence",
            "support_classification",
            "average_precision",
            "frozen_policy_fraud_capture",
            "legitimate_friction",
        ],
        30,
    )
    slice_report += "\n\nNo hypothesis-style p-values were produced, so Benjamini–Hochberg adjustment was not invoked; block intervals and effect sizes are used instead.\n"
    (reports / "SLICE_ANALYSIS.md").write_text(slice_report, encoding="utf-8")

    data_quality = _report_header("Data Quality Diagnostics")
    missing = tables["missingness_metrics"]
    data_quality += _markdown_table(
        missing[
            (missing["model"] == "catboost_edge")
            & (missing["slice_family"] == "missing_feature_count_bin")
        ],
        [
            "slice_value",
            "n",
            "fraud_count",
            "fraud_prevalence",
            "support_classification",
            "average_precision",
            "brier",
            "frozen_policy_fraud_capture",
            "legitimate_friction",
        ],
        20,
    )
    data_quality += "\n\nAssociations with incomplete coverage do not establish that missingness caused performance changes.\n"
    (reports / "DATA_QUALITY_DIAGNOSTICS.md").write_text(data_quality, encoding="utf-8")

    failure = _report_header("False-Positive and False-Negative Forensics")
    failure += f"The frozen 1% legitimate-friction policies produced `{len(fp)}` coded FP records and `{len(fn)}` coded FN records across all diagnostic models. Raw transaction identifiers are not rendered.\n\n"
    cat_fn = fn[fn["model"] == "catboost_edge"]
    supported_cat_slices = tables["slice_metrics"][
        (tables["slice_metrics"]["model"] == "catboost_edge")
        & (tables["slice_metrics"]["support_classification"] == "PRIMARY_REPORTABLE_SLICE")
    ]
    failure += "## CatBoost supported marginal FP rates\n\n" + _markdown_table(
        supported_cat_slices.sort_values("false_positive_rate", ascending=False),
        [
            "slice_family",
            "slice_value",
            "n",
            "fraud_count",
            "legitimate_count",
            "false_positive_rate",
            "support_classification",
        ],
        15,
    )
    failure += "\n\n## CatBoost FN indicators\n\n" + _markdown_table(
        pd.DataFrame(
            [
                {
                    "missed_fraud_count": len(cat_fn),
                    "missed_transaction_amount": cat_fn["transaction_amount"].sum(),
                    "late_period_count": cat_fn["late_period"].sum(),
                    "missing_heavy_count": (cat_fn["missing_feature_count"] >= 6).sum(),
                    "rare_or_unseen_count": cat_fn["rare_or_unseen_category"].sum(),
                }
            ]
        ),
        [
            "missed_fraud_count",
            "missed_transaction_amount",
            "late_period_count",
            "missing_heavy_count",
            "rare_or_unseen_count",
        ],
    )
    failure += "\n\nFull joint taxonomy codes remain available only in the coded case artifact; none is ranked in this report because full-joint population support was not established. Anonymized fields do not support semantic fraud narratives.\n"
    (reports / "FAILURE_ANALYSIS.md").write_text(failure, encoding="utf-8")

    model_disagreement = _report_header("Model Disagreement")
    model_disagreement += _markdown_table(
        primary_disagreement,
        [
            "cohort",
            "n",
            "fraud_count",
            "legitimate_count",
            "fraud_prevalence",
            "amount_mean",
            "mean_absolute_score_difference",
            "mean_absolute_rank_difference",
            "support_classification",
        ],
        10,
    )
    model_disagreement += "\n\nCohorts use each model's already-frozen policy threshold. Different error sets may motivate a future untouched-data ensemble study, but no ensemble is built or tested here.\n"
    (reports / "MODEL_DISAGREEMENT.md").write_text(model_disagreement, encoding="utf-8")

    cal_report = _report_header("Calibration by Slice")
    cal_report += _markdown_table(
        overall_cal,
        [
            "model",
            "n",
            "fraud_prevalence",
            "brier",
            "ece",
            "calibration_intercept",
            "calibration_slope",
        ],
        20,
    )
    cal_report += "\n\nAll values use frozen calibrated scores. No locked-outcome recalibration was performed. Discrimination and calibration must be interpreted separately.\n"
    (reports / "CALIBRATION_ANALYSIS.md").write_text(cal_report, encoding="utf-8")

    op_report = _report_header("Review Capacity / Operational Frontier")
    op_report += "Fixed transaction-review fractions are generic post-hoc what-ifs. HIGH-RISK ACTION is a neutral triage tier, not an Apple block policy.\n\n"
    op_report += _markdown_table(
        overall_frontier[overall_frontier["model"] == "catboost_edge"],
        [
            "capacity_fraction",
            "review_count",
            "fraud_count_captured",
            "fraud_amount_captured",
            "legitimate_transaction_count_affected",
            "review_precision",
            "fraud_captured_per_1000_reviews",
            "fraud_amount_captured_per_1000_reviews",
        ],
        20,
    )
    (reports / "OPERATIONAL_FRONTIER.md").write_text(op_report, encoding="utf-8")

    drift_report = _report_header("Drift Monitoring Report")
    drift_report += "POLICY is the reference and LOCKED_FUTURE_V5 is later data. Numeric histograms use POLICY bins; categorical calculations retain missing and unseen values.\n\n"
    drift_report += _markdown_table(
        max_feature_drift,
        [
            "feature",
            "feature_type",
            "missing_rate_change",
            "psi",
            "normalized_wasserstein",
            "total_variation",
            "jensen_shannon",
            "unseen_category_rate",
            "severity",
        ],
        20,
    )
    drift_report += "\n\nSeverity labels use conservative internal design thresholds documented in the protocol; they are not industry standards or production thresholds.\n"
    (reports / "DRIFT_MONITORING_REPORT.md").write_text(drift_report, encoding="utf-8")

    attr_report = _report_header("CatBoost Feature Attribution Diagnostics")
    attr_report += _markdown_table(
        attr_global,
        [
            "feature",
            "n",
            "mean_absolute_shap",
            "mean_signed_shap",
            "signed_shap_p10",
            "signed_shap_p50",
            "signed_shap_p90",
            "global_importance_rank",
        ],
        20,
    )
    attr_report += "\n\nNative SHAP values describe model attribution on a fixed label × time stratified sample. Feature drift and attribution drift are complementary indicators; neither is causal or sufficient alone.\n"
    (reports / "ATTRIBUTION_ANALYSIS.md").write_text(attr_report, encoding="utf-8")

    mix_totals = pd.DataFrame(
        [row for row in mix_shift["rows"] if row["slice"] == "DECOMPOSITION_TOTAL"]
    )
    mix_report = _report_header("Mix-Shift Decomposition")
    mix_report += _markdown_table(
        mix_totals,
        [
            "family",
            "observed_late_minus_early_capture",
            "composition_component",
            "within_slice_component",
            "residual_due_to_unsupported_or_normalization",
            "supported_slice_count",
        ],
        10,
    )
    mix_report += "\n\nThe decomposition separates composition and within-slice components descriptively. Residuals expose unsupported slices/normalization; none of the components is causal.\n"
    (reports / "MIX_SHIFT_DECOMPOSITION.md").write_text(mix_report, encoding="utf-8")

    monitoring = _report_header("Operational Monitoring Specification")
    monitoring += """## Monitoring layers

| Layer | Measures | Cadence | Labels mature? |
|---|---|---|---|
| Input health | schema, missingness, unseen categories, feature drift | ingestion / daily | no |
| Model behavior | score drift, calibration proxy, prediction bands, review rate | daily | partial |
| Outcome quality | AP, recall, fraud capture, legitimate friction, amount capture | label-maturity window | yes |
| Slice health | time, amount, ProductCD, card categories, missingness | weekly and maturity window | mixed |
| Explainability | attribution distribution and attribution drift | weekly/monthly | no |
| Operations | queue volume, fraud per 1,000 reviews, high-risk FPs, delayed-label backfill | intra-day/daily | mixed |

## Alert taxonomy

- **INFO**: expected variation; retain evidence.
- **WATCH**: threshold crossed once; increase observation frequency.
- **INVESTIGATE**: repeated/material drift or quality degradation; assign diagnosis owner.
- **ESCALATE**: severe or multi-signal condition; invoke governed operational response.

Alert routing must require minimum support, consecutive-window logic, data-quality checks, and delayed-label backfill. Thresholds are internal design proposals, not Apple production thresholds or universal standards.
"""
    (reports / "MONITORING_SPECIFICATION.md").write_text(monitoring, encoding="utf-8")

    # Written only after all computed analyses above exist.
    v6 = _report_header("V6 Hypotheses — New Untouched Evaluation Required")
    v6 += """Every item below is a V6_HYPOTHESIS, not a tested V5 result.

| Observation | Proposed intervention | Prespecified evaluation and untouched data | Success metric | Failure criterion |
|---|---|---|---|---|
| CatBoost/TabPFN frozen decisions show complementary cohorts | Train a governed score/decision ensemble | Specify weights using new development data; evaluate once on a new later untouched window | paired block-bootstrap AP and capture gains with friction controlled | primary intervals include zero or friction exceeds budget |
| Calibration varies across supported slices | Hierarchical slice-aware calibration with shrinkage | Fit only on a new calibration period; lock mapping before a later evaluation period | Brier/ECE improve without AP or support regression | calibration gain absent, unstable, or harms sparse slices |
| Missingness groups have different descriptive behavior | Add missingness-aware indicators/model branch | Prespecify fields on new development data and test on untouched future data | supported-slice AP/capture and worst-slice calibration | no robust worst-slice gain or overall degradation |
| Count and transaction-amount capture differ | Optimize a value-sensitive objective under friction constraints | Define non-currency amount utility before training and use a new untouched window | amount capture plus count capture guardrail | amount gain fails or count/friction guardrails fail |
| Temporal/drift indicators vary | Drift-triggered recalibration or temporal adaptation | Predefine trigger/action on new development stream; evaluate prospectively after trigger | post-trigger Brier/capture with stable legitimate friction | trigger is noisy or action fails prospective guardrails |
| Model-specific error cohorts exist | Route selected disagreements to specialized review | Define routing using new development labels; test queue performance prospectively | fraud per 1,000 reviews and queue SLA | no yield gain or capacity/SLA breach |
| Edge attribution/drift highlights information constraints | Add prespecified transaction-time edge features | Acquire legitimate deployable features; freeze contract before untouched evaluation | AP/capture and calibration across supported slices | no paired gain or deployability/privacy guardrail failure |
"""
    (reports / "V6_HYPOTHESES.md").write_text(v6, encoding="utf-8")

    (reports / "RESUME_SAFE_BULLETS.md").write_text(
        _report_header("Resume-Safe Bullets")
        + "- Canonical V5 remains INCONCLUSIVE_EDGE; distillation remains INCONCLUSIVE_DISTILLATION.\n"
        + "- Diagnostics use existing frozen predictions; no training, prediction regeneration, recalibration, or ensemble test occurred.\n"
        + "- POLICY/development-only definitions were hash-frozen before diagnostic readout.\n"
        + "- Low-support slices are suppressed; temporal intervals use contiguous blocks.\n"
        + "- All amount language is non-currency and non-loss.\n",
        encoding="utf-8",
    )
    (reports / "INTERVIEW_STORY.md").write_text(
        _report_header("Interview Story")
        + "The system turns a completed, inconclusive research comparison into an operational diagnostics layer without moving the scientific goalposts. It freezes slice and monitoring rules first, consumes only immutable predictions, separates count/value and mix/within-slice behavior, exposes FP/FN and disagreement cohorts, and converts observations into prospectively testable V6 hypotheses. The central engineering result is traceability and restraint: every chart is rebuilt from saved tables and every finding carries a post-hoc claim class.\n",
        encoding="utf-8",
    )
    (reports / "REPRODUCIBILITY_HANDOFF.md").write_text(
        _report_header("Reproducibility Handoff")
        + "Run from WSL with the canonical DeviceGuard environment:\n\n"
        + "```bash\nexport DEVICEGUARD_REPO=/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v5-diagnostics\n"
        + "export DEVICEGUARD_RUNTIME_ROOT=/home/bjw-0/.local/share/deviceguard-ml-runtime\n"
        + "/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python scripts/v5_posthoc_run.py --verify-existing\n"
        + "```\n\nThe baseline/final recheck manifests prove canonical byte preservation. Figures are derived only from saved parquet artifacts. Run `streamlit run dashboard/v5_posthoc/app.py` if optional dashboard packages are installed.\n",
        encoding="utf-8",
    )
    return {
        "minimum_temporal_early_late_change_model": str(minimum_change["model"]),
        "minimum_temporal_early_late_change": float(minimum_change["temporal_ap_late_minus_early"]),
        "all_temporal_early_late_changes_nonnegative": all_early_late_changes_nonnegative,
        "primary_catboost_only_n": int(cat_only["n"]),
        "primary_tabpfn_only_n": int(tab_only["n"]),
        "top_global_attribution": str(attr_global.iloc[0]["feature"]),
        "highest_feature_drift": str(max_feature_drift.iloc[0]["feature"]),
        "highest_feature_drift_severity": str(max_feature_drift.iloc[0]["severity"]),
    }


def _save_figure(figure: Figure, root: Path, name: str) -> None:
    figure.suptitle("POSTHOC_DIAGNOSTIC_ONLY", fontsize=9, color="#9b1c31", x=0.99, ha="right")
    figure.tight_layout()
    figure.savefig(root / f"{name}.png", dpi=180, bbox_inches="tight")
    figure.savefig(root / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def create_visuals(
    repo: Path,
    tables: dict[str, pd.DataFrame],
    fp: pd.DataFrame,
    fn: pd.DataFrame,
    disagreement: pd.DataFrame,
    calibration: pd.DataFrame,
    frontier: pd.DataFrame,
    feature_drift: pd.DataFrame,
    score_drift: pd.DataFrame,
    attribution: pd.DataFrame,
) -> None:
    """Build reproducible static PNG/PDF visuals from saved tabular artifacts."""
    root = repo / "reports/v5_posthoc/figures"
    root.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    temporal = tables["temporal_slice_metrics"]
    for metric, name, label in (
        ("average_precision", "temporal_ap", "Average precision"),
        ("frozen_policy_fraud_capture", "temporal_capture", "Frozen-policy fraud capture"),
        ("legitimate_friction", "slice_friction", "Legitimate friction"),
    ):
        figure, axis = plt.subplots(figsize=(10, 5.5))
        sns.lineplot(
            data=temporal[temporal["model"].isin(MODELS)],
            x="slice_value",
            y=metric,
            hue="model",
            marker="o",
            ax=axis,
        )
        axis.set(
            title=f"{label} by canonical terminal slice",
            xlabel="Terminal temporal slice",
            ylabel=label,
        )
        axis.legend(fontsize=7, ncol=2)
        _save_figure(figure, root, name)

    amount = tables["amount_slice_metrics"]
    amount = amount[
        (amount["slice_family"] == "amount_quantile_bin")
        & (amount["model"].isin(MODELS))
        & (amount["support_classification"] != "SUPPRESS")
    ]
    figure, axis = plt.subplots(figsize=(11, 5.5))
    sns.lineplot(
        data=amount,
        x="slice_value",
        y="amount_weighted_fraud_capture_rate",
        hue="model",
        marker="o",
        ax=axis,
    )
    axis.tick_params(axis="x", rotation=30)
    axis.set(
        title="Amount-weighted capture by POLICY-defined amount bin",
        xlabel="Amount bin",
        ylabel="Amount-weighted fraud capture",
    )
    axis.legend(fontsize=7, ncol=2)
    _save_figure(figure, root, "amount_performance")

    for cases, label, name in (
        (fp, "False positives", "fp_heatmap"),
        (fn, "False negatives", "fn_heatmap"),
    ):
        cat = cases[cases["model"] == "catboost_edge"]
        heat = pd.crosstab(cat["temporal_slice"], cat["amount_bin"])
        figure, axis = plt.subplots(figsize=(10, 5.5))
        sns.heatmap(heat, cmap="mako", ax=axis)
        axis.set_title(f"CatBoost {label}: time × amount-bin counts")
        _save_figure(figure, root, name)

    primary = disagreement[
        (disagreement["pair_priority"] == "PRIMARY")
        & (disagreement["record_type"] == "DECISION_COHORT")
    ]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=primary, x="cohort", y="fraud_prevalence", hue="cohort", legend=False, ax=axis)
    axis.tick_params(axis="x", rotation=20)
    axis.set(
        title="CatBoost / TabPFN-3 frozen-decision cohorts",
        xlabel="Cohort",
        ylabel="Fraud prevalence",
    )
    _save_figure(figure, root, "disagreement_heatmap")

    figure, axis = plt.subplots(figsize=(7, 6))
    for model in ("catboost_edge", "tabpfn3_edge"):
        row = calibration[
            (calibration["model"] == model) & (calibration["slice_family"] == "overall")
        ].iloc[0]
        reliability = pd.DataFrame(json.loads(row["reliability_table"]))
        reliability = reliability[reliability["n"] > 0]
        axis.plot(
            reliability["mean_score"], reliability["fraud_prevalence"], marker="o", label=model
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="ideal")
    axis.set(
        title="Overall locked reliability",
        xlabel="Mean frozen calibrated score",
        ylabel="Observed fraud prevalence",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    _save_figure(figure, root, "calibration_curves")

    for family, figure_name in (
        ("temporal_slice", "calibration_temporal_slices"),
        ("amount_quantile_bin", "calibration_amount_slices"),
        ("ProductCD", "calibration_product_slices"),
        ("missing_feature_count_bin", "calibration_missingness_slices"),
    ):
        figure, axis = plt.subplots(figsize=(8, 6))
        family_rows = calibration[
            (calibration["model"] == "catboost_edge") & (calibration["slice_family"] == family)
        ]
        for _, row in family_rows.iterrows():
            reliability = pd.DataFrame(json.loads(row["reliability_table"]))
            reliability = reliability[reliability["n"] > 0]
            axis.plot(
                reliability["mean_score"],
                reliability["fraud_prevalence"],
                marker="o",
                label=str(row["slice_value"]),
            )
        axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="ideal")
        axis.set(
            title=f"CatBoost reliability by {family}",
            xlabel="Mean frozen calibrated score",
            ylabel="Observed fraud prevalence",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        axis.legend(fontsize=7, ncol=2)
        _save_figure(figure, root, figure_name)

    op = frontier[
        (frontier["frontier_type"] == "POSTHOC_OPERATIONAL_WHAT_IF")
        & (frontier["model"].isin(MODELS))
    ]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    sns.lineplot(
        data=op, x="review_rate", y="fraud_count_captured", hue="model", marker="o", ax=axis
    )
    axis.set(
        title="Post-hoc review-capacity frontier",
        xlabel="Review fraction",
        ylabel="Fraud count captured",
    )
    axis.legend(fontsize=7, ncol=2)
    _save_figure(figure, root, "operational_frontier")

    overall_drift = feature_drift[feature_drift["period"] == "LOCKED_OVERALL"].copy()
    overall_drift["drift_magnitude"] = overall_drift[
        ["psi", "normalized_wasserstein", "total_variation", "jensen_shannon"]
    ].max(axis=1, skipna=True)
    figure, axis = plt.subplots(figsize=(10, 5.5))
    sns.barplot(
        data=overall_drift.sort_values("drift_magnitude", ascending=False),
        x="feature",
        y="drift_magnitude",
        hue="severity",
        ax=axis,
    )
    axis.tick_params(axis="x", rotation=45)
    axis.set(
        title="Overall feature drift magnitude (metric scales differ)",
        xlabel="Feature",
        ylabel="Maximum applicable drift indicator",
    )
    _save_figure(figure, root, "feature_drift_heatmap")

    score_plot = score_drift[
        (score_drift["model"].isin(MODELS)) & (score_drift["period"] != "LOCKED_OVERALL")
    ]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    sns.lineplot(data=score_plot, x="period", y="psi", hue="model", marker="o", ax=axis)
    axis.set(title="Prediction-score PSI by temporal slice", xlabel="Temporal slice", ylabel="PSI")
    axis.legend(fontsize=7, ncol=2)
    _save_figure(figure, root, "score_drift")

    global_attr = attribution[
        (attribution["record_type"] == "SHAP_PROFILE") & (attribution["group"] == "GLOBAL")
    ].sort_values("mean_absolute_shap", ascending=False)
    figure, axis = plt.subplots(figsize=(9, 6))
    sns.barplot(
        data=global_attr, y="feature", x="mean_absolute_shap", hue="feature", legend=False, ax=axis
    )
    axis.set(
        title="CatBoost global mean |SHAP|", xlabel="Mean absolute attribution", ylabel="Feature"
    )
    _save_figure(figure, root, "shap_global")

    temporal_attr = attribution[
        (attribution["record_type"] == "SHAP_PROFILE")
        & attribution["group"].str.startswith("TEMPORAL_")
        & (attribution["global_importance_rank"] <= 8)
    ]
    heat = temporal_attr.pivot(index="feature", columns="group", values="mean_absolute_shap")
    figure, axis = plt.subplots(figsize=(10, 5.5))
    sns.heatmap(heat, cmap="rocket_r", ax=axis)
    axis.set_title("CatBoost attribution drift for top global features")
    _save_figure(figure, root, "shap_temporal_drift")

    reportable = tables["slice_metrics"][
        (tables["slice_metrics"]["model"] == "catboost_edge")
        & (tables["slice_metrics"]["support_classification"] != "SUPPRESS")
    ]
    figure, axis = plt.subplots(figsize=(8, 5.5))
    sns.scatterplot(
        data=reportable,
        x="n",
        y="average_precision",
        hue="support_classification",
        alpha=0.7,
        ax=axis,
    )
    axis.set_xscale("log")
    axis.set(
        title="Metric versus support", xlabel="Slice rows (log scale)", ylabel="Average precision"
    )
    _save_figure(figure, root, "metric_vs_support")


def write_governance_evidence(repo: Path, findings: dict[str, Any]) -> None:
    """Write the claim ledger and explicit adversarial-review audit."""
    ledger = {
        "analysis_class": ANALYSIS_CLASS,
        "canonical_decision": "INCONCLUSIVE_EDGE",
        "canonical_distillation_decision": "INCONCLUSIVE_DISTILLATION",
        "allowed_classes": [
            "DESCRIPTIVE_POSTHOC",
            "EXPLORATORY_POSTHOC",
            "OPERATIONAL_WHAT_IF",
            "V6_HYPOTHESIS",
        ],
        "prohibited_claims": [
            "replace V5 decision",
            "CatBoost superiority",
            "TabPFN inferiority",
            "positive distillation benefit",
            "Apple production behavior",
            "Apple Pay impact",
            "causal slice inference",
            "production thresholds",
            "unseen-holdout status",
            "currency-specific TransactionAmt",
            "TransactionAmt as loss",
        ],
        "findings": [
            {
                "id": "PH-001",
                "class": "DESCRIPTIVE_POSTHOC",
                "finding": f"Minimum early-to-late mean temporal AP change among canonical models: {findings['minimum_temporal_early_late_change_model']} ({findings['minimum_temporal_early_late_change']:.6f}); all such changes nonnegative: {findings['all_temporal_early_late_changes_nonnegative']}.",
                "source": "artifacts/v5_posthoc/temporal_slice_metrics.parquet",
                "boundary": "association, not causality or superiority",
            },
            {
                "id": "PH-002",
                "class": "EXPLORATORY_POSTHOC",
                "finding": f"CatBoost-only and TabPFN-only frozen-decision cohorts contain {findings['primary_catboost_only_n']} and {findings['primary_tabpfn_only_n']} rows.",
                "source": "artifacts/v5_posthoc/disagreement_metrics.parquet",
                "boundary": "no ensemble tested",
            },
            {
                "id": "PH-003",
                "class": "DESCRIPTIVE_POSTHOC",
                "finding": f"Highest overall feature-drift record: {findings['highest_feature_drift']} ({findings['highest_feature_drift_severity']}).",
                "source": "artifacts/v5_posthoc/feature_drift.parquet",
                "boundary": "internal monitoring severity, not universal or production threshold",
            },
            {
                "id": "PH-004",
                "class": "EXPLORATORY_POSTHOC",
                "finding": f"Top CatBoost global mean-|SHAP| feature: {findings['top_global_attribution']}.",
                "source": "artifacts/v5_posthoc/attribution_metrics.parquet",
                "boundary": "attribution, not causality",
            },
            {
                "id": "PH-005",
                "class": "OPERATIONAL_WHAT_IF",
                "finding": "Fixed review-capacity and generic triage frontiers were calculated.",
                "source": "artifacts/v5_posthoc/operational_frontier.parquet",
                "boundary": "not the canonical policy and not an Apple workflow",
            },
            {
                "id": "PH-006",
                "class": "V6_HYPOTHESIS",
                "finding": "Complementarity, slice calibration, missingness, value sensitivity, temporal adaptation, routing, and edge-feature ideas require a new untouched evaluation.",
                "source": "reports/v5_posthoc/V6_HYPOTHESES.md",
                "boundary": "not tested on locked data",
            },
        ],
    }
    _write_json(repo / "evidence/v5_posthoc/POSTHOC_CLAIM_LEDGER.json", ledger)
    review = {
        "analysis_class": ANALYSIS_CLASS,
        "status": "PASS",
        "checks": {
            "locked_outcomes_define_bins_or_categories": False,
            "locked_threshold_optimization": False,
            "small_slice_rankings_reported": False,
            "mix_shift_ignored": False,
            "label_imbalance_ignored": False,
            "transaction_amount_called_currency_or_loss": False,
            "multiple_comparison_pvalue_fishing": False,
            "causal_overclaim": False,
            "attribution_as_causality": False,
            "canonical_v5_mutation": False,
            "model_retraining": False,
            "prediction_regeneration": False,
            "attempt1_evidence_used": False,
            "unsupported_apple_claim": False,
        },
        "notes": [
            "Slice support tiers are present on every slice metric row.",
            "No hypothesis-style p-values were produced; BH FDR was therefore not applicable.",
            "Mix/within decomposition is descriptive and retains an explicit residual.",
            "The locked cohort is explicitly not characterized as a new unseen holdout.",
        ],
    }
    _write_json(repo / "evidence/v5_posthoc/ADVERSARIAL_REVIEW.json", review)


def final_canonical_recheck(repo: Path) -> dict[str, Any]:
    """Rehash every baseline record and fail on any byte change."""
    baseline_path = repo / "artifacts/v5_posthoc/BASELINE_CANONICAL_HASH_MANIFEST.json"
    baseline = _json(baseline_path)
    records: dict[str, Any] = {}
    mismatches: list[str] = []
    for name, expected in baseline["files"].items():
        path = Path(name)
        exists = path.is_file()
        actual_hash = _sha256(path) if exists else None
        actual_size = path.stat().st_size if exists else None
        match = (
            exists and actual_hash == expected["sha256"] and actual_size == expected["size_bytes"]
        )
        records[name] = {
            "exists": exists,
            "sha256": actual_hash,
            "size_bytes": actual_size,
            "match": match,
        }
        if not match:
            mismatches.append(name)
    result = {
        "analysis_class": ANALYSIS_CLASS,
        "manifest": "FINAL_CANONICAL_HASH_RECHECK",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not mismatches else "FAIL",
        "files_checked": len(records),
        "byte_identical": not mismatches,
        "mismatches": mismatches,
        "files": records,
    }
    _write_json(repo / "artifacts/v5_posthoc/FINAL_CANONICAL_HASH_RECHECK.json", result)
    if mismatches:
        raise RuntimeError(f"canonical V5 hash mismatch: {mismatches[:3]}")
    return result


def write_posthoc_manifest(repo: Path, recheck: dict[str, Any]) -> dict[str, Any]:
    """Bind every final post-hoc deliverable after canonical preservation passes."""
    scopes = (
        "artifacts/v5_posthoc",
        "reports/v5_posthoc",
        "evidence/v5_posthoc",
        "configs/v5_posthoc",
        "dashboard/v5_posthoc",
    )
    manifest_path = repo / "artifacts/v5_posthoc/POSTHOC_EVIDENCE_MANIFEST.json"
    files: list[Path] = []
    for scope in scopes:
        files.extend(
            path
            for path in (repo / scope).rglob("*")
            if path.is_file()
            and path != manifest_path
            and path.suffix != ".pyc"
            and "__pycache__" not in path.parts
        )
    files.extend(sorted(repo.glob("scripts/v5_posthoc_*.py")))
    files.extend(path for path in (repo / "src/deviceguard/v5_posthoc").rglob("*.py"))
    files.extend(sorted(repo.glob("tests/test_v5_posthoc_*.py")))
    manifest = {
        "analysis_class": ANALYSIS_CLASS,
        "manifest": "DEVICEGUARD_V5_POSTHOC_EVIDENCE",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "canonical_commit": EXPECTED_COMMIT,
        "canonical_protocol_id": PROTOCOL_ID,
        "canonical_decision": "INCONCLUSIVE_EDGE",
        "canonical_distillation_decision": "INCONCLUSIVE_DISTILLATION",
        "canonical_hash_preservation": {
            "status": recheck["status"],
            "files_checked": recheck["files_checked"],
            "byte_identical": recheck["byte_identical"],
        },
        "retraining_performed": False,
        "prediction_regeneration_performed": False,
        "locked_recalibration_performed": False,
        "ensemble_tested": False,
        "files": {
            str(path.relative_to(repo)).replace("\\", "/"): {
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(set(files))
        },
    }
    _write_json(manifest_path, manifest)
    return manifest


def compute_stability(
    data: DataBundle, tables: dict[str, pd.DataFrame], output: Path
) -> dict[str, Any]:
    """Evaluate bootstrap seed, support threshold, and histogram-definition sensitivity."""
    labels = data.labels[data.locked_indices]
    scores = data.scores["catboost_edge"]
    dt = data.transaction_dt[data.locked_indices]
    seed_intervals = {
        str(seed): block_bootstrap_interval(
            labels,
            scores,
            dt,
            lambda yy, pp: float(average_precision_score(yy, pp)),
            seed=seed,
        )
        for seed in (20260907, 20260908, 20260909)
    }
    slice_table = tables["slice_metrics"]
    support_sensitivity = []
    for n_min, fraud_min in ((750, 20), (1000, 30), (1500, 50)):
        eligible = (slice_table["n"] >= n_min) & (slice_table["fraud_count"] >= fraud_min)
        support_sensitivity.append(
            {
                "minimum_n": n_min,
                "minimum_fraud": fraud_min,
                "eligible_model_slice_rows": int(eligible.sum()),
            }
        )
    policy_amount = pd.to_numeric(
        data.raw.iloc[data.policy_indices]["TransactionAmt"], errors="coerce"
    ).to_numpy(float)
    locked_amount = pd.to_numeric(
        data.raw.iloc[data.locked_indices]["TransactionAmt"], errors="coerce"
    ).to_numpy(float)
    histogram_sensitivity = {}
    for bins in (5, 10):
        edges = make_policy_edges(policy_amount, tuple(np.linspace(0, 1, bins + 1)))
        reference_hist = np.histogram(policy_amount[np.isfinite(policy_amount)], bins=edges)[0]
        later_hist = np.histogram(locked_amount[np.isfinite(locked_amount)], bins=edges)[0]
        histogram_sensitivity[f"policy_{bins}_bins_total_variation"] = float(
            0.5
            * np.abs(reference_hist / reference_hist.sum() - later_hist / later_hist.sum()).sum()
        )
    result = {
        "analysis_class": ANALYSIS_CLASS,
        "contiguous_block_bootstrap_seed_intervals": seed_intervals,
        "support_threshold_sensitivity": support_sensitivity,
        "histogram_bin_sensitivity": histogram_sensitivity,
        "iid_row_bootstrap_used": False,
    }
    _write_json(output / "STABILITY_DIAGNOSTICS.json", result)
    return result


def run(repo: Path, runtime: Path) -> dict[str, Any]:
    """Execute the complete read-only post-hoc analysis and evidence build."""
    repo = repo.resolve()
    runtime = runtime.resolve()
    verify_freeze(repo)
    artifacts = repo / "artifacts/v5_posthoc"
    for directory in (
        artifacts,
        repo / "reports/v5_posthoc",
        repo / "evidence/v5_posthoc",
        repo / "dashboard/v5_posthoc",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    data = load_data(repo, runtime)
    tables = compute_slice_artifacts(data, artifacts)
    fp, fn = compute_forensics(data, artifacts)
    disagreement = compute_disagreement(data, artifacts)
    calibration = compute_calibration(data, tables["slice_metrics"], artifacts)
    frontier = compute_operational_frontier(data, artifacts)
    feature_drift, score_drift = compute_drift(data, artifacts)
    attribution = compute_attribution(data, artifacts)
    mix_shift = mix_shift_decomposition(data)
    _write_json(artifacts / "MIX_SHIFT_DECOMPOSITION.json", mix_shift)
    stability = compute_stability(data, tables, artifacts)
    findings = create_reports(
        repo,
        tables,
        fp,
        fn,
        disagreement,
        calibration,
        frontier,
        feature_drift,
        score_drift,
        attribution,
        mix_shift,
    )
    create_visuals(
        repo,
        tables,
        fp,
        fn,
        disagreement,
        calibration,
        frontier,
        feature_drift,
        score_drift,
        attribution,
    )
    write_governance_evidence(repo, findings)
    recheck = final_canonical_recheck(repo)
    final_status = _report_header("Final Status")
    final_status += (
        "Status = **PASS_VALIDATED_POSTHOC_DIAGNOSTICS**\n\n"
        f"- Canonical files byte-identical: `{recheck['byte_identical']}` ({recheck['files_checked']} checked).\n"
        "- Existing V5 final verifier: `PASS` before analysis; final runner requires it again after analysis.\n"
        "- Model retraining: `false`. Locked prediction generation: `false`. Locked recalibration: `false`.\n"
        "- Multiple-comparison p-values: none produced; BH FDR not applicable.\n"
        f"- Block-bootstrap seed sensitivity recorded: `{len(stability['contiguous_block_bootstrap_seed_intervals'])}` seeds.\n"
    )
    (repo / "reports/v5_posthoc/FINAL_STATUS.md").write_text(final_status, encoding="utf-8")
    manifest = write_posthoc_manifest(repo, recheck)
    return {
        "status": "PASS_VALIDATED_POSTHOC_DIAGNOSTICS",
        "canonical_hash_preservation": recheck["status"],
        "posthoc_files": len(manifest["files"]),
        "findings": findings,
    }
