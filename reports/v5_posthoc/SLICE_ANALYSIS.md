# Slice Analysis

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

`1467` model/slice records passed a prespecified support tier; suppressed rows remain count-only and are excluded from failure rankings.

| slice_family | slice_value | n | fraud_count | legitimate_count | fraud_prevalence | support_classification | average_precision | frozen_policy_fraud_capture | legitimate_friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P_emaildomain_group | aol.com | 2847 | 55 | 2792 | 0.01932 | PRIMARY_REPORTABLE_SLICE | 0.019 | 0 | 0.001433 |
| dist1_bin | Q50_Q75 | 6074 | 88 | 5986 | 0.01449 | PRIMARY_REPORTABLE_SLICE | 0.02977 | 0 | 0.0003341 |
| card2_group | 361.0 | 810 | 22 | 788 | 0.02716 | EXPLORATORY_LOW_SUPPORT | 0.03975 | 0 | 0 |
| card2_group | 360.0 | 1576 | 16 | 1560 | 0.01015 | EXPLORATORY_LOW_SUPPORT | 0.04009 | 0 | 0 |
| amount_quantile_bin | AMTQ_06 | 676 | 20 | 656 | 0.02959 | EXPLORATORY_LOW_SUPPORT | 0.04115 | 0 | 0 |
| card2_group | 170.0 | 1831 | 57 | 1774 | 0.03113 | PRIMARY_REPORTABLE_SLICE | 0.04582 | 0 | 0.003946 |
| ProductCD | W | 45426 | 900 | 44526 | 0.01981 | PRIMARY_REPORTABLE_SLICE | 0.0479 | 0.003333 | 0.0004492 |
| addr1_group | 191.0 | 1486 | 20 | 1466 | 0.01346 | EXPLORATORY_LOW_SUPPORT | 0.05047 | 0 | 0 |
| addr1_group | 191.0 | 1486 | 20 | 1466 | 0.01346 | EXPLORATORY_LOW_SUPPORT | 0.05047 | 0 | 0 |
| dist1_bin | Q75_Q95 | 5007 | 121 | 4886 | 0.02417 | PRIMARY_REPORTABLE_SLICE | 0.05174 | 0 | 0 |
| amount_log_bin | AMTL_06 | 879 | 33 | 846 | 0.03754 | EXPLORATORY_LOW_SUPPORT | 0.05237 | 0 | 0 |
| email_presence_pattern | BOTH_PRESENT_DIFFERENT | 41927 | 895 | 41032 | 0.02135 | PRIMARY_REPORTABLE_SLICE | 0.05572 | 0.006704 | 0.0005362 |
| addr1_group | 204.0 | 4423 | 134 | 4289 | 0.0303 | PRIMARY_REPORTABLE_SLICE | 0.06001 | 0.01493 | 0.002098 |
| addr1_group | 204.0 | 4423 | 134 | 4289 | 0.0303 | PRIMARY_REPORTABLE_SLICE | 0.06001 | 0.01493 | 0.002098 |
| R_emaildomain_group |  | 45796 | 927 | 44869 | 0.02024 | PRIMARY_REPORTABLE_SLICE | 0.06079 | 0.01402 | 0.000468 |
| addr1_group | 126.0 | 1547 | 34 | 1513 | 0.02198 | PRIMARY_REPORTABLE_SLICE | 0.06085 | 0 | 0.0006609 |
| addr1_group | 126.0 | 1547 | 34 | 1513 | 0.02198 | PRIMARY_REPORTABLE_SLICE | 0.06085 | 0 | 0.0006609 |
| addr1_group | OTHER | 11411 | 291 | 11120 | 0.0255 | PRIMARY_REPORTABLE_SLICE | 0.06365 | 0.01375 | 0.002518 |
| addr1_group | OTHER | 11411 | 291 | 11120 | 0.0255 | PRIMARY_REPORTABLE_SLICE | 0.06365 | 0.01375 | 0.002518 |
| addr1_group | 181.0 | 1334 | 43 | 1291 | 0.03223 | PRIMARY_REPORTABLE_SLICE | 0.0637 | 0 | 0 |
| addr1_group | 181.0 | 1334 | 43 | 1291 | 0.03223 | PRIMARY_REPORTABLE_SLICE | 0.0637 | 0 | 0 |
| addr1_group | 315.0 | 2195 | 54 | 2141 | 0.0246 | PRIMARY_REPORTABLE_SLICE | 0.06371 | 0 | 0.001401 |
| addr1_group | 315.0 | 2195 | 54 | 2141 | 0.0246 | PRIMARY_REPORTABLE_SLICE | 0.06371 | 0 | 0.001401 |
| dist1_missing | PRESENT | 25921 | 520 | 25401 | 0.02006 | PRIMARY_REPORTABLE_SLICE | 0.06459 | 0.005769 | 0.0004724 |
| card5_group | 117.0 | 2689 | 22 | 2667 | 0.008181 | EXPLORATORY_LOW_SUPPORT | 0.06846 | 0 | 0.0007499 |
| addr1_group | 441.0 | 2095 | 57 | 2038 | 0.02721 | PRIMARY_REPORTABLE_SLICE | 0.07102 | 0.01754 | 0.001963 |
| addr1_group | 441.0 | 2095 | 57 | 2038 | 0.02721 | PRIMARY_REPORTABLE_SLICE | 0.07102 | 0.01754 | 0.001963 |
| addr1_group | 299.0 | 4409 | 54 | 4355 | 0.01225 | PRIMARY_REPORTABLE_SLICE | 0.07245 | 0.09259 | 0.004592 |
| addr1_group | 299.0 | 4409 | 54 | 4355 | 0.01225 | PRIMARY_REPORTABLE_SLICE | 0.07245 | 0.09259 | 0.004592 |
| P_emaildomain_group | yahoo.com | 9833 | 225 | 9608 | 0.02288 | PRIMARY_REPORTABLE_SLICE | 0.0748 | 0.01333 | 0.0009367 |

No hypothesis-style p-values were produced, so Benjamini–Hochberg adjustment was not invoked; block intervals and effect sizes are used instead.
