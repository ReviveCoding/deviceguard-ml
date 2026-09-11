# Reproducibility Handoff

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

Run from WSL with the canonical DeviceGuard environment:

```bash
export DEVICEGUARD_REPO=/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v5-diagnostics
export DEVICEGUARD_RUNTIME_ROOT=/home/bjw-0/.local/share/deviceguard-ml-runtime
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python scripts/v5_posthoc_run.py --verify-existing
```

The baseline/final recheck manifests prove canonical byte preservation. Figures are derived only from saved parquet artifacts. Run `streamlit run dashboard/v5_posthoc/app.py` if optional dashboard packages are installed.
