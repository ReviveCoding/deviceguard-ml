# Operational Monitoring Specification

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

## Monitoring layers

| Layer | Measures | Cadence | Labels mature? |
|---|---|---|---|
| Input health | schema, missingness, unseen categories, feature drift | ingestion / daily | no |
| Model behavior | score drift, calibration proxy, prediction bands, review rate | daily | partial |
| Outcome quality | AP, recall, fraud capture, legitimate friction, amount capture | label-maturity window | yes |
| Slice health | time, amount, ProductCD, card categories, missingness | weekly and maturity window | mixed |
| Explainability | attribution distribution and attribution drift | weekly/monthly | no |
| Operations | queue volume, fraud per 1,000 reviews, high-risk FPs, delayed-label backfill | intra-day/daily | mixed |

## Alert taxonomy

- **INFO**: expected variation; retain evidence.
- **WATCH**: threshold crossed once; increase observation frequency.
- **INVESTIGATE**: repeated/material drift or quality degradation; assign diagnosis owner.
- **ESCALATE**: severe or multi-signal condition; invoke governed operational response.

Alert routing must require minimum support, consecutive-window logic, data-quality checks, and delayed-label backfill. Thresholds are internal design proposals, not Apple production thresholds or universal standards.
