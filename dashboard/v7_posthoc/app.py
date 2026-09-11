"""Read-only V7 operational-diagnostics dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
diagnostics = json.loads((ROOT / "artifacts/v7_posthoc/OPERATIONAL_DIAGNOSTICS.json").read_text())

st.set_page_config(page_title="DeviceGuard-ML V7 diagnostics", layout="wide")
st.title("DeviceGuard-ML V7 operational diagnostics")
st.caption(
    "Read-only descriptive post-hoc evidence; no retraining, recalibration, or causal claims."
)

st.subheader("Calibration slices")
slice_rows = []
for row in diagnostics["calibration_slices"]:
    if row["supported"]:
        slice_rows.append(
            {
                "family": row["slice_family"],
                "slice": row["slice"],
                "model": row["model"],
                "Brier": row["metrics"]["brier"],
                "ECE": row["metrics"]["ece"],
                "slope": row["metrics"]["calibration_slope"],
                "intercept": row["metrics"]["calibration_intercept"],
            }
        )
slices = pd.DataFrame(slice_rows)
st.dataframe(slices, width="stretch", hide_index=True)

st.subheader("Privacy and utility")
privacy = pd.DataFrame(diagnostics["privacy_utility"]["rows"])
st.plotly_chart(
    px.line(
        privacy.sort_values("epsilon"),
        x="epsilon",
        y="global_AP",
        color="design",
        markers=True,
        hover_data=["noise_multiplier", "Brier", "ECE", "wall_seconds", "SecAgg_enabled"],
    ),
    width="stretch",
)

st.subheader("Cross-generation descriptive comparison")
cross = pd.DataFrame(diagnostics["cross_generation"])
st.dataframe(
    cross[["model", "average_precision", "roc_auc", "brier", "ece"]],
    width="stretch",
    hide_index=True,
)

st.subheader("Compact versus portable XGBoost disagreement")
st.json(diagnostics["disagreement"])

st.warning(
    "DESCRIPTIVE_POSTHOC only. Apple runtime remains blocked; synthetic partitions "
    "are not users or devices."
)
