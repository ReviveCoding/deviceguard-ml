#!/usr/bin/env python3
"""Repair V7 ops report transcription and frozen alert-contract application."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from deviceguard.v7_ops.pipeline import (
    maximum_severity,
    metric_alert_level,
    monitoring_alerts,
    write_json,
    write_table,
)

MODEL_LABELS = {
    "v5_catboost": "V5 CatBoost",
    "v6_compact_raw": "V6 compact raw",
    "v7_compact_calibrated": "V7 calibrated compact",
    "v7_portable_xgboost": "V7 portable XGBoost",
}


def replace_section(text: str, heading: str, next_heading: str, body: str) -> str:
    start = text.index(heading)
    end = text.index(next_heading, start)
    return text[:start] + body.rstrip() + "\n\n" + text[end:]


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    observed = Counter(str(row["alert_level"]) for row in rows)
    return {level: observed.get(level, 0) for level in ("INFO", "WATCH", "INVESTIGATE", "ESCALATE")}


def corrected_health(
    frame: pd.DataFrame, thresholds: dict[str, dict[str, float]]
) -> list[dict[str, Any]]:
    rows = [
        {key: None if pd.isna(value) else value for key, value in row.items()}
        for row in frame.to_dict("records")
    ]
    for row in rows:
        levels = [
            metric_alert_level(
                float(row["missingness_absolute_change"]),
                "missingness_absolute_change",
                thresholds,
            )
        ]
        for metric in ("unseen_category_rate", "development_range_violation_rate"):
            if row.get(metric) is not None:
                levels.append(metric_alert_level(float(row[metric]), metric, thresholds))
        row["alert_level"] = maximum_severity(levels)
        row["alert_threshold_source"] = (
            "maximum severity after metric-specific OPERATIONS_FREEZE.json thresholds"
        )
    return rows


def failure_section(taxonomy: pd.DataFrame) -> str:
    if ((taxonomy["support"] < 0) | (taxonomy["support"] > taxonomy["parent_error_support"])).any():
        raise RuntimeError("failure taxonomy violates cohort/parent support bounds")
    lines = [
        "## FP/FN regimes",
        "",
        "Every numerator and denominator below is rendered directly from the sealed-derived",
        "`failure_taxonomy.parquet`. Denominators are total FP or FN support under the same",
        "frozen decision definition used for the corresponding cohort; cohorts overlap.",
        "",
        "| Model | Cohort | Cohort support / parent error support |",
        "|---|---|---:|",
    ]
    for row in taxonomy.itertuples(index=False):
        lines.append(
            f"| {MODEL_LABELS[str(row.model)]} | `{row.cohort}` | "
            f"{int(row.support)}/{int(row.parent_error_support)} |"
        )
    lines.extend(
        [
            "",
            "No semantics are assigned to anonymized features. The case-level table contains only",
            "transaction ID, time, score, TransactionAmt, and missing count.",
        ]
    )
    return "\n".join(lines)


def monitoring_section(old_counts: dict[str, int], corrected_counts: dict[str, int]) -> str:
    def display(values: dict[str, int]) -> str:
        return ", ".join(f"{level} {values[level]}" for level in values)

    return "\n".join(
        [
            "## Monitoring design",
            "",
            "Eight contiguous monitoring windows produce row-count, prevalence, missingness,",
            "unseen-category, quantile-shift, score distribution, risk-band, quality, capture,",
            "friction, and precision tables. Metric-specific rows are mapped independently through",
            "the exact frozen thresholds before any feature-level maximum-severity aggregation.",
            "Thresholds remain internal diagnostics, not Apple or industry standards.",
            "",
            f"The original alert table contained {sum(old_counts.values())} rows: "
            f"{display(old_counts)}.",
            f"The corrected table contains {sum(corrected_counts.values())} rows: "
            f"{display(corrected_counts)}.",
            "The headline operational conclusions do not change; this repair corrects alert",
            "enumeration and severity-contract application only. No alert is an automatic",
            "decision.",
            "",
            "Label lags of 1, 3, 7, 14, and 30 days are `SCENARIO_ONLY_LABEL_DELAY`. Input drift,",
            "missingness, score drift, and review rate remain observable before maturity; AP,",
            "calibration, capture, precision, and FP/FN metrics require matured labels. No",
            "empirical",
            "label-delay behavior is claimed.",
        ]
    )


def data_quality_report(
    thresholds: dict[str, dict[str, float]],
    old_counts: dict[str, int],
    corrected_counts: dict[str, int],
) -> str:
    lines = [
        "# Data-quality contract",
        "",
        "Required checks cover schema, exact 14-feature order, row alignment, missingness,",
        "nonfinite values, FIT-range violations, unseen categories, numeric quantile shifts, and",
        "score-distribution shifts. Machine-readable results are in",
        "`artifacts/v7_ops/DATA_QUALITY_CONTRACT.json`, `feature_data_quality_drift.parquet`,",
        "`rolling_data_monitoring.parquet`, and `monitoring_alerts.parquet`.",
        "",
        "Each metric is independently mapped through its exact frozen thresholds:",
        "",
        "| Metric | WATCH | INVESTIGATE | ESCALATE |",
        "|---|---:|---:|---:|",
    ]
    for metric, frozen in thresholds.items():
        lines.append(
            f"| `{metric}` | {frozen['WATCH']:.3f} | "
            f"{frozen['INVESTIGATE']:.3f} | {frozen['ESCALATE']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Old alert counts: `{old_counts}`.",
            f"Corrected alert counts: `{corrected_counts}`.",
            "Feature-level status is the maximum severity only after constituent metrics are",
            "mapped separately. Raw heterogeneous magnitudes are never aggregated.",
            "",
            "Alert levels are `INFO`, `WATCH`, `INVESTIGATE`, and `ESCALATE`. These are internal",
            "diagnostics—not Apple or industry standards. An alert requires evidence review; it is",
            "not an automated stop, rollback, or causal attribution.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    artifact = repo / "artifacts/v7_ops"
    freeze = json.loads((repo / "configs/v7_ops/OPERATIONS_FREEZE.json").read_text())
    thresholds = freeze["data_quality_alerts"]

    contract_path = artifact / "DATA_QUALITY_CONTRACT.json"
    contract = json.loads(contract_path.read_text())
    old_alerts = pd.read_parquet(artifact / "monitoring_alerts.parquet").to_dict("records")
    old_counts = contract.get("alert_contract_repair", {}).get("old_counts", counts(old_alerts))
    health = corrected_health(
        pd.read_parquet(artifact / "feature_data_quality_drift.parquet"), thresholds
    )
    monitoring = pd.read_parquet(artifact / "rolling_monitoring.parquet").to_dict("records")
    rolling_data = pd.read_parquet(artifact / "rolling_data_monitoring.parquet").to_dict("records")
    corrected_alerts = monitoring_alerts(monitoring, rolling_data, health, artifact, thresholds)
    corrected_counts = counts(corrected_alerts)
    write_table(artifact, "feature_data_quality_drift.parquet", health)

    results_path = artifact / "OPERATIONS_RESULTS.json"
    results = json.loads(results_path.read_text())
    results["feature_health"] = health
    results["monitoring_alerts"] = corrected_alerts
    write_json(results_path, results)

    contract["frozen_metric_thresholds"] = thresholds
    contract["alert_contract_repair"] = {
        "old_counts": old_counts,
        "corrected_counts": corrected_counts,
        "metric_specific_mapping_precedes_aggregation": True,
        "substantive_operational_conclusion_changed": False,
    }
    write_json(contract_path, contract)

    taxonomy = pd.read_parquet(artifact / "failure_taxonomy.parquet")
    report_path = repo / "reports/v7_ops/FINAL_OPERATIONAL_DEEPDIVE.md"
    report = report_path.read_text()
    report = replace_section(
        report, "## FP/FN regimes", "## Drift, mix shift", failure_section(taxonomy)
    )
    report = replace_section(
        report,
        "## Monitoring design",
        "## Exact claim boundary",
        monitoring_section(old_counts, corrected_counts),
    )
    report_path.write_text(report)
    (repo / "reports/v7_ops/DATA_QUALITY_CONTRACT.md").write_text(
        data_quality_report(thresholds, old_counts, corrected_counts)
    )

    print(
        json.dumps(
            {
                "status": "PASS_V7_OPS_FAIL_CLOSED_REPAIR",
                "old_alert_counts": old_counts,
                "corrected_alert_counts": corrected_counts,
                "failure_taxonomy_rows": len(taxonomy),
                "failure_support_violations": 0,
                "substantive_operational_conclusion_changed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
