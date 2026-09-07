# Open-Core / External Synthesis

Evidence classes remain separate; no metrics are averaged across them.

- `V1_OPEN_CORE_SIMULATED`: decision remains BLOCK_DEPLOYMENT.
- `V2_ADVANCED_OPEN_CORE_SIMULATED`: RETAIN_XGBOOST.
- `V2_DISTILLATION_SUPPLEMENT_SIMULATED`: same-seed EDGE distillation AP difference +0.0244, secondary evidence only.
- `V4_IEEE_CIS_PUBLIC_EXTERNAL`: CONFIRM_XGBOOST.
- `V4_TABPFN_PUBLIC_EXTERNAL`: not evaluated because the TabPFN-3 weight license was not accepted.
- `APPLE_DEVICE_RUNTIME`: BLOCKED_EXTERNAL.

IEEE-CIS confirms the direction of the v2 XGBoost conclusion. The tested neural models remain well behind realistic FULL tree ensembles. FULL models outperform the EDGE candidates here, although model and contract differ and anonymous features have no asserted device semantics. The simulated distillation improvement motivates a future public-data edge-transfer experiment; it is not itself public external validation.
