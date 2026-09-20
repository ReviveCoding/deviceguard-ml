# Frozen policy and customer-friction audit

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

The five rows below are CatBoost's **global frozen** legitimate-friction budgets from the sealed locked readout. The JSON table contains the same five budgets for every model. A budget is a POLICY selection target; observed locked friction can differ.

| Budget | Threshold | Observed legitimate friction | Fraud capture | Reviews | Review yield |
| --- | --- | --- | --- | --- | --- |
| 0.10% | 0.37330126031737787 | 0.102% | 2.350% | 110 | 47.27% |
| 0.25% | 0.32522189257587908 | 0.238% | 4.383% | 232 | 41.81% |
| 0.50% | 0.28436667221188733 | 0.519% | 8.450% | 482 | 38.80% |
| 1.00% | 0.24142132557098628 | 1.038% | 13.556% | 890 | 33.71% |
| 2.00% | 0.18681452818356539 | 1.926% | 21.419% | 1569 | 30.21% |

At the frozen 1% threshold, ProductCD `C` has 9.204% legitimate friction (n=6,481, fraud=951) and contributes 509/590 false positives (86.27%). This is a product-code slice, not a causal explanation. The existing `operational_frontier.parquet` contains separate top-transaction-capacity what-ifs; those are not the canonical legitimate-friction policies. Slice × budget heatmaps beyond 1% require missing aligned row-level predictions. A new block-bootstrap interval for this cohort cannot be computed without those rows.
