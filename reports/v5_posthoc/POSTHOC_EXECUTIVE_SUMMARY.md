# V5 posthoc failure and monitoring summary

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

**Scientific boundary.** CatBoost is the AP point-estimate leader (0.191319); its paired AP interval versus TabPFN-3 is [-0.003963, 0.025244]. The controlled decision remains `INCONCLUSIVE_EDGE`; distillation remains `INCONCLUSIVE_DISTILLATION`.

**Temporal.** In the existing eight windows, CatBoost AP falls by 0.139630 from T5 to T7. The existing within-window block intervals are [0.192873, 0.368338] and [0.080285, 0.209366]. This is a posthoc point-estimate trajectory, not a paired significant change test.

**Friction and missed fraud.** ProductCD `C` contributes 509 of 590 FP; ProductCD `W` contributes 897 of 1,913 FN at CatBoost's global frozen 1% threshold. The highest supported 10-bin ECE is 0.032028 in ProductCD `C`.

**Drift and disagreement.** POLICY-reference `dist1` normalized Wasserstein is 0.720859. CatBoost-only and TabPFN-only decisions contain 451 and 352 rows with observed fraud prevalence 31.49% and 29.83%. The top-1% risk-set Jaccard is 0.331828; across frozen decisions, CatBoost alone errs on 414 rows, TabPFN alone on 389, and both on 2089. These are descriptive overlaps; no ensemble was built.

**Amount.** Count capture 13.556% versus TransactionAmt-weighted capture 7.944%. TransactionAmt is not observed loss.

**Limit.** The current WSL runtime contains none of the 65 sealed runtime files. New FIT-derived/row-level slicing, OOD, ten-window temporal analysis, disagreement tails, and per-budget slice maps are blocked. Existing validated posthoc artifacts were reused; no GPU process, training, or prediction generation occurred.
