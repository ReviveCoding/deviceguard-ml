"""Read-only Streamlit/Plotly dashboard for sealed V6 post-hoc artifacts."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/v6_posthoc"

st.set_page_config(page_title="DeviceGuard V6 Diagnostics", layout="wide")
st.title("DeviceGuard-ML V6 Operational Diagnostics")
st.warning("DESCRIPTIVE/EXPLORATORY POSTHOC only. Host metrics are not Apple runtime measurements.")

page = st.sidebar.radio("View", ["Slices", "Novelty", "Federated", "Deployment", "Evidence"])
if page == "Slices":
    table = pd.read_parquet(ARTIFACTS / "slice_metrics.parquet")
    family = st.selectbox("Slice family", sorted(table["slice_family"].unique()))
    active = table[
        (table["slice_family"] == family) & (table["support_classification"] != "SUPPRESS")
    ]
    st.plotly_chart(
        px.bar(active, x="slice_value", y="average_precision", color="model", barmode="group"),
        use_container_width=True,
    )
    st.dataframe(active, use_container_width=True)
elif page == "Novelty":
    table = pd.read_parquet(ARTIFACTS / "drift_conditioned_novelty.parquet")
    st.plotly_chart(px.bar(table, x="regime", y="fn_recovery_fraction"), use_container_width=True)
    st.dataframe(pd.read_parquet(ARTIFACTS / "novelty_cohorts.parquet"), use_container_width=True)
elif page == "Federated":
    table = pd.read_parquet(ARTIFACTS / "federated_round_convergence.parquet")
    st.plotly_chart(
        px.line(
            table, x="round", y="average_precision", color="design", line_dash="noise_multiplier"
        ),
        use_container_width=True,
    )
    st.dataframe(
        pd.read_parquet(ARTIFACTS / "federated_privacy_frontier.parquet"), use_container_width=True
    )
elif page == "Deployment":
    st.dataframe(
        pd.read_parquet(ARTIFACTS / "compression_calibration_frontier.parquet"),
        use_container_width=True,
    )
    st.dataframe(
        pd.read_parquet(ARTIFACTS / "coreml_size_quality_frontier.parquet"),
        use_container_width=True,
    )
else:
    st.json((ARTIFACTS / "MONITORING_SPECIFICATION.json").read_text())
    st.json((ARTIFACTS / "UNAVAILABLE_DIAGNOSTICS.json").read_text())
