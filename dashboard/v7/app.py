"""Read-only DeviceGuard-ML V7 evidence dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]


def load(relative: str):  # type: ignore[no-untyped-def]
    return json.loads((ROOT / relative).read_text())


st.set_page_config(page_title="DeviceGuard-ML V7", layout="wide")
st.title("DeviceGuard-ML V7 evidence dashboard")
st.caption(
    "Read-only PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT and "
    "EXTERNAL_PUBLIC_METHOD_VALIDATION evidence. No Apple runtime claim."
)

canonical = load("artifacts/v7/CANONICAL_RESULTS.json")
frontier = load("artifacts/v7/PRIVACY_UTILITY_FRONTIER.json")
external = load("external_validation/v7/EXTERNAL_VALIDATION.json")

st.subheader("Canonical IEEE-CIS reanalysis")
canonical_rows = []
for name, values in canonical["results"].items():
    canonical_rows.append(
        {
            "model": name,
            "AP": values["average_precision"],
            "ROC-AUC": values["roc_auc"],
            "Brier": values["brier"],
            "ECE": values["ece"],
            "capture": values["fraud_capture"],
            "friction": values["legitimate_friction"],
        }
    )
st.dataframe(pd.DataFrame(canonical_rows), use_container_width=True, hide_index=True)

st.subheader("Formal privacy-utility frontier")
privacy = pd.DataFrame(frontier["rows"])
st.plotly_chart(
    px.scatter(
        privacy,
        x="epsilon",
        y="global_AP",
        color="design",
        symbol="SecAgg_enabled",
        hover_data=["noise_multiplier", "Brier", "ECE", "wall_seconds"],
    ),
    use_container_width=True,
)
st.dataframe(privacy, use_container_width=True, hide_index=True)

st.subheader("External public method validation")
external_rows = [
    {"model": row["model"], **row["evaluation"], "calibration": row["selected_calibration"]}
    for row in external["models"]
]
st.dataframe(pd.DataFrame(external_rows), use_container_width=True, hide_index=True)

st.info(
    "Core ML conversion is static Linux evidence. Xcode compilation, Core ML runtime, "
    "physical-device latency, and Neural Engine execution remain BLOCKED_EXTERNAL."
)
