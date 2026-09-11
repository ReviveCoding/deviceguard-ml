# Data Quality Diagnostics

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

| slice_value | n | fraud_count | fraud_prevalence | support_classification | average_precision | brier | frozen_policy_fraud_capture | legitimate_friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1-2 | 52226 | 1256 | 0.02405 | PRIMARY_REPORTABLE_SLICE | 0.08863 | 0.02292 | 0.03662 | 0.001825 |
| 3-5 | 6812 | 957 | 0.1405 | PRIMARY_REPORTABLE_SLICE | 0.3028 | 0.1111 | 0.2654 | 0.08488 |
| 6+ | 16 | 0 | 0 | SUPPRESS |  |  |  |  |

Associations with incomplete coverage do not establish that missingness caused performance changes.
