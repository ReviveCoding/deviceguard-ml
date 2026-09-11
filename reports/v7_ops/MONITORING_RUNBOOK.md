# Monitoring runbook

This is a generic `OPERATIONAL_WHAT_IF` runbook, not an Apple operating procedure.
Alerts are diagnostic prompts, never automatic causal diagnoses.

## Diagnosis tree

```text
schema/data alert
  -> input health investigation
score drift
  -> feature drift + attribution drift
review-rate increase
  -> threshold stability + mix shift
quality degradation
  -> slice analysis + FP/FN taxonomy
calibration degradation
  -> reliability + population mix
privacy/federated issue
  -> accountant ledger + client dispersion + round convergence
```

| Trigger | Inspect | Required evidence | Escalate when | Roll back when | New version required when |
|---|---|---|---|---|---|
| Schema/data | schema, order, types, missingness, nonfinite, ranges, categories | contract result, ingestion sample, upstream change record | incompatible schema/order, nonfinite scores, repeated ESCALATE | current serving input violates the signed feature contract | legitimate upstream schema or feature semantics must change |
| Score drift | PSI, Wasserstein, risk-band mix, feature and attribution drift | window table, reference bins, sealed model hash | persistent INVESTIGATE/ESCALATE or queue impact | drift causes unsafe/unbounded action volume | stable new population cannot be handled by the frozen contract |
| Review-rate increase | frozen threshold, queue count, same-friction diagnostic, mix shift | score distribution and threshold displacement | staffing/capacity limit is exceeded | downstream review capacity or safety guardrail is breached | a prospectively governed policy/model change is needed |
| Quality degradation | AP/AUC, capture, friction, slices, FP/FN taxonomy | matured labels, support tier, block interval | supported degradation repeats beyond agreed tolerance | validated quality/safety rollback gate is crossed | errors persist after data/serving defects are excluded |
| Calibration degradation | Brier/ECE, slope/intercept, tails, reliability, mix | matured labels and reliability counts | supported tail/slice degradation is persistent | probability-dependent action violates a validated guardrail | recalibration or model change must be developed as a new version |
| Privacy/federated | event ledger, epsilon/delta, client dispersion, convergence, failures | signed accountant ledger, round/client evidence, SecAgg completion | ledger mismatch, unsupported epsilon, client collapse, failed rounds | privacy budget or protocol integrity gate is violated | privacy mechanism, client partitioning, or training protocol changes |

Rollback means returning to the last separately validated artifact and policy bundle;
this analysis does not authorize any actual rollback. Retraining, recalibration, or a
threshold change requires a separately frozen development and prospective validation
cycle.
