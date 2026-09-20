# Frozen-decision error concentration

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

CatBoost at its global frozen 1% threshold: TP 300, FP 590, FN 1,913, TN 56,251. ProductCD partitions the 59,054 locked rows, so its FP and FN contributions sum exactly to the overall counts. ProductCD `H` falls below the requested primary n gate and is shown as exploratory for completeness.

| ProductCD | Support | n | Fraud | FP | FP share | FN | FN share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C | PRIMARY | 6481 | 951 | 509 | 86.27% | 697 | 36.43% |
| H | EXPLORATORY | 1772 | 112 | 38 | 6.44% | 89 | 4.65% |
| R | PRIMARY | 2938 | 137 | 20 | 3.39% | 119 | 6.22% |
| S | PRIMARY | 2437 | 113 | 3 | 0.51% | 111 | 5.80% |
| W | PRIMARY | 45426 | 900 | 20 | 3.39% | 897 | 46.89% |

**Friction hotspot:** ProductCD `C` contributes 509 of 590 FP. **Missed-fraud hotspot:** ProductCD `W` contributes 897 of 1913 FN (46.89%). These are counts and shares, not causal feature effects. The validated coded FP/FN tables support additional existing heatmaps; full FN-vs-TP and FP-vs-TN feature-distribution comparisons need all rows. See the [ProductCD FP/FN Pareto](figures/fn_fp_productcd_pareto.png). No new slice interval was estimable from aggregate counts.
