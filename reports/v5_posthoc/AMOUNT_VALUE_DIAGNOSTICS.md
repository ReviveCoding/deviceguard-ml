# Transaction Amount / Value Diagnostics

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

Bins were fixed from POLICY transaction amounts before locked readout. Count capture and amount-weighted capture are reported separately.

| slice_family | slice_value | n | fraud_count | frozen_policy_fraud_capture | amount_weighted_fraud_capture_rate | legitimate_transaction_amount_affected |
| --- | --- | --- | --- | --- | --- | --- |
| amount_quantile_bin | AMTQ_00 | 5916 | 438 | 0.153 | 0.1793 | 3486 |
| amount_quantile_bin | AMTQ_01 | 8836 | 331 | 0.2508 | 0.2568 | 4329 |
| amount_quantile_bin | AMTQ_02 | 14701 | 363 | 0.1377 | 0.1391 | 3952 |
| amount_quantile_bin | AMTQ_03 | 15144 | 432 | 0.05787 | 0.05078 | 6106 |
| amount_quantile_bin | AMTQ_04 | 8613 | 324 | 0.1235 | 0.1136 | 1.587e+04 |
| amount_quantile_bin | AMTQ_05 | 5168 | 305 | 0.1148 | 0.06916 | 7074 |
| amount_quantile_bin | AMTQ_06 | 676 | 20 | 0 | 0 | 0 |
| amount_log_bin | AMTL_03 | 953 | 137 | 0.05109 | 0.05847 | 178.2 |
| amount_log_bin | AMTL_04 | 35298 | 1253 | 0.1716 | 0.1457 | 1.694e+04 |
| amount_log_bin | AMTL_05 | 21838 | 790 | 0.09873 | 0.07992 | 2.37e+04 |
| amount_log_bin | AMTL_06 | 879 | 33 | 0 | 0 | 0 |