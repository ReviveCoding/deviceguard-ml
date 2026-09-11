# Calibration by Slice

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

| model | n | fraud_prevalence | brier | ece | calibration_intercept | calibration_slope |
| --- | --- | --- | --- | --- | --- | --- |
| catboost_edge | 59054 | 0.03747 | 0.03308 | 0.004265 | -0.1327 | 0.9523 |
| tabpfn3_edge | 59054 | 0.03747 | 0.03333 | 0.001851 | -0.2356 | 0.9326 |
| tabm_mini_edge | 59054 | 0.03747 | 0.03335 | 0.004814 | 0.1374 | 1.067 |
| tabm_edge | 59054 | 0.03747 | 0.03341 | 0.005251 | 0.1098 | 1.056 |
| ft_transformer_edge | 59054 | 0.03747 | 0.03346 | 0.003598 | -0.05198 | 1 |
| tabm_mini_edge_distilled | 59054 | 0.03747 | 0.03347 | 0.003701 | 0.08857 | 1.046 |
| tabm_mini_edge_plain | 59054 | 0.03747 | 0.0335 | 0.003865 | 0.065 | 1.04 |
| xgboost_edge | 59054 | 0.03747 | 0.03351 | 0.001971 | -0.2052 | 0.932 |
| logistic_edge | 59054 | 0.03747 | 0.03451 | 0.004671 | -0.06959 | 1.011 |

All values use frozen calibrated scores. No locked-outcome recalibration was performed. Discrimination and calibration must be interpreted separately.
