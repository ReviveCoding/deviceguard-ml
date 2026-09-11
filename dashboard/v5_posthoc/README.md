# DeviceGuard-ML V5 post-hoc dashboard

**POSTHOC_DIAGNOSTIC_ONLY** — Canonical V5 decision = **INCONCLUSIVE_EDGE**.

The dashboard is a read-only view over saved parquet evidence. It neither runs models nor writes canonical artifacts.

From the repository root in the canonical WSL environment:

```bash
python -m pip install -r dashboard/v5_posthoc/requirements.txt
streamlit run dashboard/v5_posthoc/app.py
```

Transaction amount has no assumed currency and is not treated as financial loss. Review-capacity controls are generic post-hoc what-ifs, not production thresholds or an Apple workflow.
