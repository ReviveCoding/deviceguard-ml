# Post-Hoc Reproducibility Handoff

> `DESCRIPTIVE_POSTHOC` / `EXPLORATORY_POSTHOC` / `OPERATIONAL_WHAT_IF`. Cross-generation rows are `DESCRIPTIVE_CROSS_GENERATION_POSTHOC`. These findings do not alter canonical V5 or V6 decisions.

Run `scripts/v6_posthoc_verify.py` for the sealed evidence. Inputs are saved canonical V5/V6 predictions plus immutable raw IEEE-CIS features and role indices. The protocol and freeze precede result readout. The dashboard source is read-only and loads only `artifacts/v6_posthoc` tables. Plotly 7.0 is available, while Streamlit runtime is `BLOCKED_SOFTWARE_DEPENDENCY`; no canonical environment was changed to satisfy it. Never rerun canonical inference to fill unavailable cohorts.
