# Reproducibility Handoff

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

Use `/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python` with `PYTHONPATH=src` for source experiments; use isolated `envs/coreml-v6` and `envs/federated-v6` for portability/federated dependencies. The frozen order is preflight → development → Core ML/host/federated → Freeze B → canonical → verifier. Never rerun canonical selection against locked outcomes. Runtime models are hash-bound by Freeze B and the evidence manifest.
