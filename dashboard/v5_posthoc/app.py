"""Read-only local dashboard for DeviceGuard-ML V5 post-hoc diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ANALYSIS_CLASS = "POSTHOC_DIAGNOSTIC_ONLY"
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/v5_posthoc"


def load_table(name: str, root: Path = ARTIFACTS) -> pd.DataFrame:
    """Load an allowlisted diagnostics table without any write path."""
    allowed = {
        "slice_metrics",
        "temporal_slice_metrics",
        "amount_slice_metrics",
        "categorical_slice_metrics",
        "missingness_metrics",
        "intersection_slice_metrics",
        "false_positive_cases",
        "false_negative_cases",
        "disagreement_metrics",
        "calibration_metrics",
        "operational_frontier",
        "feature_drift",
        "score_drift",
        "attribution_metrics",
    }
    if name not in allowed:
        raise ValueError(f"unknown diagnostics table: {name}")
    return pd.read_parquet(root / f"{name}.parquet")


def main() -> None:
    import plotly.express as px
    import streamlit as st

    st.set_page_config(page_title="DeviceGuard-ML V5 Diagnostics", layout="wide")
    st.error(ANALYSIS_CLASS)
    st.title("DeviceGuard-ML V5 Operational Diagnostics")
    st.caption(
        "Canonical V5 decision = INCONCLUSIVE_EDGE · Distillation = INCONCLUSIVE_DISTILLATION"
    )
    pages = [
        "Executive Overview",
        "Temporal Performance",
        "Slice Explorer",
        "Amount / Value Analysis",
        "False Positives",
        "False Negatives",
        "Model Disagreement",
        "Calibration",
        "Drift Monitoring",
        "Feature Attribution",
        "Review Capacity / Operational Frontier",
        "Evidence & Claim Boundaries",
    ]
    page = st.sidebar.radio("Page", pages)
    if page == "Executive Overview":
        temporal = load_table("temporal_slice_metrics")
        st.metric("Canonical locked rows", f"{int(temporal.groupby('model')['n'].sum().iloc[0]):,}")
        st.info(
            "This dashboard is read-only. Controls filter saved post-hoc tables and cannot "
            "modify canonical artifacts."
        )
        st.dataframe(
            temporal.drop_duplicates("model")[
                [
                    "model",
                    "temporal_ap_late_minus_early",
                    "temporal_ap_volatility_std",
                    "temporal_trend",
                ]
            ],
            use_container_width=True,
        )
    elif page == "Temporal Performance":
        table = load_table("temporal_slice_metrics")
        metric = st.selectbox(
            "Metric",
            [
                "average_precision",
                "frozen_policy_fraud_capture",
                "legitimate_friction",
                "brier",
                "ece",
            ],
        )
        st.plotly_chart(
            px.line(table, x="slice_value", y=metric, color="model", markers=True),
            use_container_width=True,
        )
        st.dataframe(table, use_container_width=True)
    elif page == "Slice Explorer":
        table = load_table("slice_metrics")
        family = st.selectbox("Slice family", sorted(table["slice_family"].dropna().unique()))
        model = st.selectbox("Model", sorted(table["model"].dropna().unique()))
        show = table[(table["slice_family"] == family) & (table["model"] == model)]
        st.dataframe(show, use_container_width=True)
    elif page == "Amount / Value Analysis":
        table = load_table("amount_slice_metrics")
        st.warning("Transaction amount has no assumed currency and is not interpreted as loss.")
        st.plotly_chart(
            px.scatter(
                table[table["support_classification"] != "SUPPRESS"],
                x="frozen_policy_fraud_capture",
                y="amount_weighted_fraud_capture_rate",
                color="model",
                hover_data=["slice_family", "slice_value", "n"],
            ),
            use_container_width=True,
        )
        st.dataframe(table, use_container_width=True)
    elif page in {"False Positives", "False Negatives"}:
        name = "false_positive_cases" if page == "False Positives" else "false_negative_cases"
        table = load_table(name)
        model = st.selectbox("Model", sorted(table["model"].unique()))
        st.dataframe(table[table["model"] == model].head(1000), use_container_width=True)
        st.caption("Case IDs are stable hashes; raw transaction IDs are not exposed.")
    elif page == "Model Disagreement":
        table = load_table("disagreement_metrics")
        st.dataframe(table, use_container_width=True)
        st.info("No ensemble is built or tested on locked data.")
    elif page == "Calibration":
        table = load_table("calibration_metrics")
        overall = table[table["slice_family"] == "overall"]
        st.plotly_chart(
            px.scatter(
                overall,
                x="brier",
                y="ece",
                color="model",
                hover_data=["calibration_slope", "calibration_intercept"],
            ),
            use_container_width=True,
        )
        st.dataframe(table, use_container_width=True)
    elif page == "Drift Monitoring":
        feature = load_table("feature_drift")
        score = load_table("score_drift")
        st.plotly_chart(
            px.scatter(
                feature, x="feature", y="psi", color="severity", facet_row="period", height=900
            ),
            use_container_width=True,
        )
        st.dataframe(score, use_container_width=True)
        st.caption(
            "Severity thresholds are conservative internal design choices, not universal standards."
        )
    elif page == "Feature Attribution":
        table = load_table("attribution_metrics")
        group = st.selectbox(
            "SHAP profile", sorted(table[table["record_type"] == "SHAP_PROFILE"]["group"].unique())
        )
        show = table[
            (table["record_type"] == "SHAP_PROFILE") & (table["group"] == group)
        ].sort_values("mean_absolute_shap")
        st.plotly_chart(
            px.bar(show, x="mean_absolute_shap", y="feature", orientation="h"),
            use_container_width=True,
        )
        st.caption(
            "Attribution is not causality; attribution drift complements but does not replace "
            "feature drift."
        )
    elif page == "Review Capacity / Operational Frontier":
        table = load_table("operational_frontier")
        what_if = table[table["frontier_type"] == "POSTHOC_OPERATIONAL_WHAT_IF"]
        st.plotly_chart(
            px.line(
                what_if, x="review_rate", y="fraud_count_captured", color="model", markers=True
            ),
            use_container_width=True,
        )
        st.warning(
            "These are generic post-hoc what-ifs, not production thresholds or an Apple workflow."
        )
    else:
        ledger = json.loads(
            (ROOT / "evidence/v5_posthoc/POSTHOC_CLAIM_LEDGER.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (ARTIFACTS / "POSTHOC_EVIDENCE_MANIFEST.json").read_text(encoding="utf-8")
        )
        st.json(ledger)
        st.success(f"Canonical byte preservation: {manifest['canonical_hash_preservation']}")


if __name__ == "__main__":
    main()
