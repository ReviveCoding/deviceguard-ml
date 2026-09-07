# External Model Comparison

V3 external decision: `BLOCK_EXTERNAL`.

No authorized public benchmark outcome exists, so Logistic, XGBoost, CatBoost,
TabM, TabM-mini, FT-Transformer, and TabPFN-3 have no V3 external metrics or
ranking. V2's `RETAIN_XGBOOST` decision remains intact and is not presented as
an IEEE-CIS result.

| Evidence class | Status | Model conclusion |
|---|---|---|
| V1 Open-Core simulated | Complete | `BLOCK_DEPLOYMENT` |
| V2 advanced Open-Core simulated | Complete | `RETAIN_XGBOOST` |
| V2 paired distillation simulated | Complete, secondary | Distillation improved matched student AP |
| V3 IEEE-CIS external | Blocked | No external model selection |
| V3 TabPFN external | Blocked | No foundation-model comparison |

No controlled novel-family metric is assigned to IEEE-CIS. Model-specific
calibration and matched-friction thresholds remain mandatory when the external
protocol resumes.
