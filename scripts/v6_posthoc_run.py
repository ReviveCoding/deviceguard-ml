# ruff: noqa: E501
"""Run read-only V6 post-hoc slice, novelty, deployment, FL, and monitoring diagnostics."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from deviceguard.v5_posthoc.core import expected_calibration_error
from deviceguard.v5_posthoc.pipeline import build_slices, load_data
from deviceguard.v6.core import stable_budget
from deviceguard.v6_posthoc.core import support_classification

POSTHOC = "DESCRIPTIVE_POSTHOC"
CROSS = "DESCRIPTIVE_CROSS_GENERATION_POSTHOC"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    value.update(path.read_bytes())
    return value.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            default=lambda item: item.item() if isinstance(item, np.generic) else item,
        )
        + "\n"
    )


def metrics(
    labels: np.ndarray, scores: np.ndarray, decisions: np.ndarray, amounts: np.ndarray
) -> dict[str, Any]:
    fraud = labels == 1
    legitimate = ~fraud
    selected_fraud = decisions & fraud
    selected_legitimate = decisions & legitimate
    result = {
        "n": len(labels),
        "fraud_count": int(fraud.sum()),
        "legitimate_count": int(legitimate.sum()),
        "average_precision": float(average_precision_score(labels, scores))
        if fraud.any()
        else None,
        "roc_auc": float(roc_auc_score(labels, scores))
        if fraud.any() and legitimate.any()
        else None,
        "brier": float(np.mean((labels - scores) ** 2)),
        "ece": expected_calibration_error(labels, scores),
        "fraud_capture": float(selected_fraud.sum() / max(1, fraud.sum())),
        "legitimate_friction": float(selected_legitimate.sum() / max(1, legitimate.sum())),
        "false_positive": int(selected_legitimate.sum()),
        "false_negative": int((fraud & ~decisions).sum()),
        "review_precision": float(labels[decisions].mean()) if decisions.any() else None,
        "review_efficiency_per_1000": float(1000 * selected_fraud.sum() / max(1, decisions.sum())),
        "amount_weighted_descriptive_capture": float(
            amounts[selected_fraud].sum() / max(1e-12, amounts[fraud].sum())
        ),
    }
    return result


def supported_row(
    analysis_class: str,
    model: str,
    family: str,
    value: str,
    labels: np.ndarray,
    scores: np.ndarray,
    decisions: np.ndarray,
    amounts: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    row = {
        "analysis_class": analysis_class,
        "model": model,
        "slice_family": family,
        "slice_value": value,
        **metrics(labels[mask], scores[mask], decisions[mask], amounts[mask]),
    }
    support = support_classification(row["n"], row["fraud_count"], row["legitimate_count"])
    row["support_classification"] = support
    if support == "SUPPRESS":
        for name in (
            "average_precision",
            "roc_auc",
            "brier",
            "ece",
            "fraud_capture",
            "legitimate_friction",
            "review_precision",
            "review_efficiency_per_1000",
            "amount_weighted_descriptive_capture",
        ):
            row[name] = None
    return row


def main() -> None:
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    freeze_path = repo / "configs/v6_posthoc/POSTHOC_DIAGNOSTICS_FREEZE.json"
    freeze = json.loads(freeze_path.read_text())
    protocol_path = repo / "configs/v6_posthoc/POSTHOC_DIAGNOSTICS_PROTOCOL.json"
    if freeze["protocol_sha256"] != digest(protocol_path):
        raise RuntimeError("post-hoc protocol hash mismatch")
    if subprocess_commit(repo) != freeze["canonical_commit"]:
        raise RuntimeError("post-hoc must begin at immutable canonical commit")
    canonical_manifest = repo / "evidence/v6/V6_EVIDENCE_MANIFEST.json"
    binding = json.loads(
        (repo / "evidence/v6_posthoc/BASELINE_CANONICAL_V6_BINDING.json").read_text()
    )
    if digest(canonical_manifest) != binding["canonical_manifest_sha256"]:
        raise RuntimeError("canonical V6 manifest changed")

    data = load_data(repo, runtime)
    slices, missing_counts = build_slices(data)
    locked = data.locked_indices
    labels = data.labels[locked]
    amounts = (
        pd.to_numeric(data.raw.iloc[locked]["TransactionAmt"], errors="coerce")
        .fillna(0)
        .to_numpy(float)
    )
    v6_score = np.load(
        runtime / "runs/v6/locked_scores/compact_mlp_distilled__LOCKED_FUTURE_V5.npy"
    ).astype(float)
    xgb_score = np.load(
        runtime / "runs/v6/locked_scores/xgboost_edge_cuda__LOCKED_FUTURE_V5.npy"
    ).astype(float)
    novelty_score = np.load(
        runtime / "runs/v6/locked_scores/novelty_isolation_forest__LOCKED_FUTURE_V5.npy"
    ).astype(float)
    v6_decision = stable_budget(v6_score, 0.01)
    xgb_decision = stable_budget(xgb_score, 0.01)
    novelty_decision = stable_budget(novelty_score, 0.005, eligible=~v6_decision)
    combined = v6_decision | novelty_decision
    v5_score = data.scores["catboost_edge"]
    v5_decision = v5_score >= data.thresholds["catboost_edge"]

    slice_families = {
        "temporal_slice": slices["temporal_slice"],
        "amount_quantile_bin": slices["amount_quantile_bin"],
        "ProductCD": slices["ProductCD"],
        "card4": slices["card4"],
        "card6": slices["card6"],
        "email_presence_pattern": slices["email_presence_pattern"],
        "missingness_bin": slices["missing_feature_count_bin"],
        "dist1_bin": slices["dist1_bin"],
        "dist2_bin": slices["dist2_bin"],
        "addr1_group": slices["addr1_group"],
        "addr2_group": slices["addr2_group"],
    }
    rows = []
    cross_rows = []
    for family, groups in slice_families.items():
        for value in sorted(pd.unique(groups).astype(str)):
            mask = groups.astype(str) == value
            rows.append(
                supported_row(
                    POSTHOC,
                    "compact_mlp_distilled",
                    family,
                    value,
                    labels,
                    v6_score,
                    v6_decision,
                    amounts,
                    mask,
                )
            )
            rows.append(
                supported_row(
                    POSTHOC,
                    "supervised_plus_novelty",
                    family,
                    value,
                    labels,
                    v6_score,
                    combined,
                    amounts,
                    mask,
                )
            )
            cross_rows.append(
                supported_row(
                    CROSS,
                    "V5_catboost_edge",
                    family,
                    value,
                    labels,
                    v5_score,
                    v5_decision,
                    amounts,
                    mask,
                )
            )
            cross_rows.append(
                supported_row(
                    CROSS,
                    "V6_compact_mlp_distilled",
                    family,
                    value,
                    labels,
                    v6_score,
                    v6_decision,
                    amounts,
                    mask,
                )
            )
    slice_table = pd.DataFrame(rows)
    cross_table = pd.DataFrame(cross_rows)
    output = repo / "artifacts/v6_posthoc"
    output.mkdir(parents=True, exist_ok=True)
    slice_table.to_parquet(output / "slice_metrics.parquet", index=False)
    cross_table.to_parquet(output / "v5_v6_matched_slice_metrics.parquet", index=False)

    disagreement = pd.DataFrame(
        [
            {
                "analysis_class": POSTHOC,
                "comparison": "compact_vs_xgboost",
                "both_selected": int((v6_decision & xgb_decision).sum()),
                "compact_only": int((v6_decision & ~xgb_decision).sum()),
                "xgboost_only": int((~v6_decision & xgb_decision).sum()),
                "neither": int((~v6_decision & ~xgb_decision).sum()),
                "decision_disagreement_rate": float((v6_decision != xgb_decision).mean()),
                "score_correlation": float(np.corrcoef(v6_score, xgb_score)[0, 1]),
            }
        ]
    )
    disagreement.to_parquet(output / "model_disagreement.parquet", index=False)

    cohort_rows = []
    for name, mask in {
        "NOVELTY_RECOVERED_FALSE_NEGATIVE": novelty_decision & (labels == 1),
        "NOVELTY_ONLY_FALSE_POSITIVE": novelty_decision & (labels == 0),
        "SUPERVISED_FALSE_NEGATIVE_NOT_RECOVERED": (labels == 1) & ~combined,
        "SUPERVISED_TRUE_POSITIVE": (labels == 1) & v6_decision,
    }.items():
        cohort_rows.append(
            {
                "analysis_class": POSTHOC,
                "cohort": name,
                "n": int(mask.sum()),
                "mean_transaction_amount_descriptive": float(amounts[mask].mean())
                if mask.any()
                else None,
                "median_transaction_amount_descriptive": float(np.median(amounts[mask]))
                if mask.any()
                else None,
                "mean_novelty_score": float(novelty_score[mask].mean()) if mask.any() else None,
                "missing_feature_count_mean": float(
                    missing_counts["missing_feature_count"][mask].mean()
                )
                if mask.any()
                else None,
            }
        )
    pd.DataFrame(cohort_rows).to_parquet(output / "novelty_cohorts.parquet", index=False)

    novelty_slice_rows = []
    regimes = {
        **{
            f"TEMPORAL_{name}": slices["temporal_slice"].astype(str) == name
            for name in sorted(pd.unique(slices["temporal_slice"]))
        },
        "HIGH_FEATURE_DRIFT_PERIOD": np.isin(slices["temporal_slice"], ["T7", "T8"]),
        "LOWER_DRIFT_PERIOD": np.isin(slices["temporal_slice"], ["T1", "T2", "T3", "T4"]),
        "MISSING_HEAVY": missing_counts["missing_feature_count"] >= 6,
        "HIGH_AMOUNT": amounts >= np.quantile(amounts, 0.9),
        "RARE_OR_UNSEEN_CATEGORY": np.isin(slices["ProductCD"], ["UNSEEN_IN_DEVELOPMENT"])
        | np.isin(slices["P_emaildomain_group"], ["OTHER", "UNSEEN_IN_DEVELOPMENT"]),
    }
    for name, mask in regimes.items():
        false_negative = mask & (labels == 1) & ~v6_decision
        recovered = false_negative & novelty_decision
        novelty_slice_rows.append(
            {
                "analysis_class": "EXPLORATORY_POSTHOC",
                "regime": name,
                "n": int(mask.sum()),
                "supervised_false_negatives": int(false_negative.sum()),
                "recovered_false_negatives": int(recovered.sum()),
                "fn_recovery_fraction": float(recovered.sum() / max(1, false_negative.sum())),
                "additional_legitimate_reviews": int(
                    (mask & novelty_decision & (labels == 0)).sum()
                ),
            }
        )
    pd.DataFrame(novelty_slice_rows).to_parquet(
        output / "drift_conditioned_novelty.parquet", index=False
    )

    canonical = json.loads((repo / "artifacts/v6/CANONICAL_RESULTS.json").read_text())
    host = json.loads((repo / "artifacts/v6/HOST_RESOURCE_RESULTS.json").read_text())
    coreml = json.loads((repo / "artifacts/v6/COREML_ARTIFACT_MANIFEST.json").read_text())
    federated = json.loads((repo / "artifacts/v6/FEDERATED_CANONICAL_RESULTS.json").read_text())
    compression = pd.DataFrame(
        [{"analysis_class": POSTHOC, **row} for row in canonical["source_compression"]]
    )
    compression.to_parquet(output / "compression_calibration_frontier.parquet", index=False)
    pd.DataFrame([{"analysis_class": POSTHOC, **row} for row in host["rows"]]).to_parquet(
        output / "host_quality_frontier.parquet", index=False
    )
    coreml_rows = [
        {
            "analysis_class": POSTHOC,
            "artifact": name,
            "bytes": row["bytes"],
            "deployment_target": row["deployment_target"],
            "model_type": row["model_type"],
            "source_quality_reference": "compact_mlp_plain_fp32_aggregate",
            "source_average_precision": canonical["results"]["compact_mlp_plain"][
                "average_precision"
            ],
            "coreml_runtime_quality": None,
            "runtime_status": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
        }
        for name, row in coreml["artifacts"].items()
    ]
    pd.DataFrame(coreml_rows).to_parquet(
        output / "coreml_size_quality_frontier.parquet", index=False
    )
    pd.DataFrame([{"analysis_class": POSTHOC, **row} for row in federated["rows"]]).to_parquet(
        output / "federated_privacy_frontier.parquet", index=False
    )
    history = json.loads((repo / "artifacts/v6/FEDERATED_RESULTS.json").read_text())["runs"]
    round_rows = [
        {
            "analysis_class": POSTHOC,
            "design": run["design"],
            "noise_multiplier": run["noise_multiplier"],
            **point,
        }
        for run in history
        for point in run["history"]
    ]
    pd.DataFrame(round_rows).to_parquet(output / "federated_round_convergence.parquet", index=False)

    overall = []
    for model, score, decision in (
        ("V5_catboost_edge", v5_score, v5_decision),
        ("V6_compact_mlp_distilled", v6_score, v6_decision),
        ("V6_supervised_plus_novelty", v6_score, combined),
    ):
        overall.append(
            {"analysis_class": CROSS, "model": model, **metrics(labels, score, decision, amounts)}
        )
    pd.DataFrame(overall).to_parquet(output / "v5_v6_overall_comparison.parquet", index=False)
    temporal = cross_table[
        (cross_table["slice_family"] == "temporal_slice")
        & (cross_table["support_classification"] == "PRIMARY_REPORTABLE_SLICE")
    ]
    summary = {
        "analysis_class": CROSS,
        "canonical_v6_commit": freeze["canonical_commit"],
        "overall": overall,
        "temporal_ap_volatility": {
            model: float(group["average_precision"].std())
            for model, group in temporal.groupby("model")
        },
        "worst_supported_slice": {
            model: {
                "slice_family": group.loc[group["average_precision"].idxmin(), "slice_family"],
                "slice_value": group.loc[group["average_precision"].idxmin(), "slice_value"],
                "average_precision": float(group["average_precision"].min()),
            }
            for model, group in cross_table[
                cross_table["support_classification"] == "PRIMARY_REPORTABLE_SLICE"
            ].groupby("model")
        },
        "confirmatory": False,
        "causal": False,
    }
    write_json(output / "CROSS_GENERATION_SUMMARY.json", summary)
    write_json(
        output / "UNAVAILABLE_DIAGNOSTICS.json",
        {
            "analysis_class": POSTHOC,
            "compressed_row_level_slice_flips": "NOT_RUN_CANONICAL_SCORES_NOT_PERSISTED_AND_POSTHOC_FREEZE_PROHIBITS_REGENERATION",
            "centralized_vs_federated_row_error_cohorts": "NOT_RUN_CANONICAL_FEDERATED_SCORES_NOT_PERSISTED_AND_POSTHOC_FREEZE_PROHIBITS_REGENERATION",
            "dp_epsilon_utility_frontier": "NOT_AVAILABLE_NO_FORMAL_ACCOUNTANT",
            "secure_aggregation_overhead": "NOT_AVAILABLE_AUTHENTICATED_SECAGGPLUS_BLOCKED",
        },
    )
    write_json(
        output / "MONITORING_SPECIFICATION.json",
        {
            "analysis_class": "OPERATIONAL_WHAT_IF",
            "read_only": True,
            "input_health": ["schema", "missingness", "unseen_categories", "feature drift"],
            "supervised": ["score drift", "calibration", "review rate", "slice metrics"],
            "novelty": [
                "anomaly score drift",
                "novelty queue size",
                "novelty-only yield",
                "overlap",
            ],
            "deployment": ["package size", "host surrogate", "Core ML conversion integrity"],
            "federated": [
                "round convergence",
                "participating synthetic clients",
                "update norms",
                "client dispersion",
                "communication cost",
            ],
            "privacy": [
                "clipping fraction",
                "accountant status",
                "epsilon/delta only if formal",
                "SecAgg+ status",
            ],
            "outcome": [
                "AP",
                "fraud capture",
                "legitimate friction",
                "amount-weighted descriptive capture",
                "FN recovery",
            ],
        },
    )


def subprocess_commit(repo: Path) -> str:
    import subprocess

    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


if __name__ == "__main__":
    main()
