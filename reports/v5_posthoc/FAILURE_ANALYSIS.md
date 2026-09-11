# False-Positive and False-Negative Forensics

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

The frozen 1% legitimate-friction policies produced `4749` coded FP records and `17763` coded FN records across all diagnostic models. Raw transaction identifiers are not rendered.

## CatBoost supported marginal FP rates

| slice_family | slice_value | n | fraud_count | legitimate_count | false_positive_rate | support_classification |
| --- | --- | --- | --- | --- | --- | --- |
| card3_group | 185.0 | 5244 | 882 | 4362 | 0.1155 | PRIMARY_REPORTABLE_SLICE |
| R_emaildomain_group | gmail.com | 5368 | 795 | 4573 | 0.1061 | PRIMARY_REPORTABLE_SLICE |
| ProductCD | C | 6481 | 951 | 5530 | 0.09204 | PRIMARY_REPORTABLE_SLICE |
| addr2_group | MISSING | 6459 | 949 | 5510 | 0.0902 | PRIMARY_REPORTABLE_SLICE |
| addr1_group | MISSING | 6459 | 949 | 5510 | 0.0902 | PRIMARY_REPORTABLE_SLICE |
| missing_address_fields_count_bin | 1-2 | 6459 | 949 | 5510 | 0.0902 | PRIMARY_REPORTABLE_SLICE |
| addr2_missing | MISSING | 6459 | 949 | 5510 | 0.0902 | PRIMARY_REPORTABLE_SLICE |
| addr2_group | MISSING | 6459 | 949 | 5510 | 0.0902 | PRIMARY_REPORTABLE_SLICE |
| addr1_group | MISSING | 6459 | 949 | 5510 | 0.0902 | PRIMARY_REPORTABLE_SLICE |
| addr1_missing | MISSING | 6459 | 949 | 5510 | 0.0902 | PRIMARY_REPORTABLE_SLICE |
| missing_feature_count_bin | 3-5 | 6812 | 957 | 5855 | 0.08488 | PRIMARY_REPORTABLE_SLICE |
| card2_group | 545.0 | 1577 | 204 | 1373 | 0.07356 | PRIMARY_REPORTABLE_SLICE |
| card5_group | 138.0 | 1946 | 194 | 1752 | 0.06279 | PRIMARY_REPORTABLE_SLICE |
| dist2_missing | PRESENT | 3128 | 454 | 2674 | 0.04039 | PRIMARY_REPORTABLE_SLICE |
| amount_quantile_bin | AMTQ_00 | 5916 | 438 | 5478 | 0.03687 | PRIMARY_REPORTABLE_SLICE |

## CatBoost FN indicators

| missed_fraud_count | missed_transaction_amount | late_period_count | missing_heavy_count | rare_or_unseen_count |
| --- | --- | --- | --- | --- |
| 1913 | 3.143e+05 | 544 | 0 | 1567 |

Full joint taxonomy codes remain available only in the coded case artifact; none is ranked in this report because full-joint population support was not established. Anonymized fields do not support semantic fraud narratives.
