# Temporal Diagnostics

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

Eight terminal slices reuse the canonical stable TransactionDT ordering. Intervals resample contiguous blocks, never IID rows.

| model | temporal_ap_early_mean | temporal_ap_late_mean | temporal_ap_late_minus_early | temporal_ap_volatility_std | temporal_trend |
| --- | --- | --- | --- | --- | --- |
| tabpfn3_edge | 0.1874 | 0.1885 | 0.001049 | 0.04512 | NON_MONOTONIC |
| ft_transformer_edge | 0.173 | 0.1745 | 0.001476 | 0.03927 | NON_MONOTONIC |
| catboost_edge | 0.1956 | 0.2026 | 0.006993 | 0.0508 | NON_MONOTONIC |
| xgboost_edge | 0.1718 | 0.1893 | 0.01748 | 0.04433 | NON_MONOTONIC |
| tabm_mini_edge | 0.1732 | 0.1976 | 0.02443 | 0.05527 | NON_MONOTONIC |
| tabm_edge | 0.1667 | 0.1998 | 0.03307 | 0.05495 | NON_MONOTONIC |
| logistic_edge | 0.1077 | 0.1458 | 0.03811 | 0.02891 | NON_MONOTONIC |

Observed changes may combine population mix and within-slice behavior and are not causal.
