# Drift Monitoring Report

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

POLICY is the reference and LOCKED_FUTURE_V5 is later data. Numeric histograms use POLICY bins; categorical calculations retain missing and unseen values.

| feature | feature_type | missing_rate_change | psi | normalized_wasserstein | total_variation | jensen_shannon | unseen_category_rate | severity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dist1 | numeric | 0.02965 | 0.002036 | 0.7209 |  |  |  | ESCALATE |
| dist2 | numeric | -0.003082 | 0.01407 | 0.1101 |  |  |  | WATCH |
| card1 | categorical_or_anonymized_code | 0 |  |  | 0.1952 | 0.09645 | 0.05547 | WATCH |
| TransactionAmt | numeric | 0 | 0.002099 | 0.05866 |  |  |  | INFO |
| card2 | categorical_or_anonymized_code | 0.001659 |  |  | 0.07847 | 0.01611 | 1.693e-05 | INFO |
| R_emaildomain | categorical_or_anonymized_code | 0 |  |  | 0.04882 | 0.008002 | 8.467e-05 | INFO |
| ProductCD | categorical_or_anonymized_code | 0 |  |  | 0.04511 | 0.005811 | 0 | INFO |
| card6 | categorical_or_anonymized_code | 0 |  |  | 0.04137 | 0.001753 | 0 | INFO |
| card5 | categorical_or_anonymized_code | -5.08e-05 |  |  | 0.03962 | 0.004516 | 0.0002709 | INFO |
| addr1 | categorical_or_anonymized_code | 0.003658 |  |  | 0.03698 | 0.003713 | 0.0001693 | INFO |
| P_emaildomain | categorical_or_anonymized_code | 0 |  |  | 0.03365 | 0.001702 | 0 | INFO |
| card4 | categorical_or_anonymized_code | 0 |  |  | 0.01046 | 0.0001389 | 0 | INFO |
| card3 | categorical_or_anonymized_code | -1.693e-05 |  |  | 0.005216 | 0.001464 | 0.0009991 | INFO |
| addr2 | categorical_or_anonymized_code | 0.003658 |  |  | 0.004233 | 0.0009002 | 0.0005757 | INFO |

Severity labels use conservative internal design thresholds documented in the protocol; they are not industry standards or production thresholds.
