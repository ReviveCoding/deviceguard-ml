# Model Disagreement

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

| cohort | n | fraud_count | legitimate_count | fraud_prevalence | amount_mean | mean_absolute_score_difference | mean_absolute_rank_difference | support_classification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BOTH_HIGH_RISK | 439 | 158 | 281 | 0.3599 |  |  |  | SUPPRESS |
| CATBOOST_ONLY | 451 | 142 | 309 | 0.3149 |  |  |  | SUPPRESS |
| COMPARATOR_ONLY | 352 | 105 | 247 | 0.2983 |  |  |  | SUPPRESS |
| NEITHER | 5.781e+04 | 1808 | 5.6e+04 | 0.03127 | 137.6 | 0.01616 | 0.168 | PRIMARY_REPORTABLE_SLICE |

Cohorts use each model's already-frozen policy threshold. Different error sets may motivate a future untouched-data ensemble study, but no ensemble is built or tested here.
