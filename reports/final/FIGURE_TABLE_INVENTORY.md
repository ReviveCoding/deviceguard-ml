# Final Technical Report Figure and Table Inventory

## Flagship figures

1. **F1 — DeviceGuard reliability lifecycle `[S]`**
   - transaction-time features → model → calibration → policy → review/action → delayed label → monitoring → next version
   - Purpose: establish the report thesis that reliability is a system property.

2. **F2 — Evidence lineage and Freeze DAG `[C/S]`**
   - V1/V2 simulated → V3 external closure → V4 public external → V5 controlled EDGE → V5 diagnostics → V6 deployment/privacy → V7 closure → V7 ops → CI
   - Distinguish iterative program evolution from experiment-level freezing.

3. **F3 — V5 controlled EDGE comparison `[C]`**
   - AP point estimates with 95% paired temporal-block intervals.
   - Highlight `INCONCLUSIVE_EDGE`, not point-rank winner language.

4. **F4 — Calibration reliability before/after `[C]`**
   - V6 raw compact vs V7 isotonic calibrated.
   - Include Brier, ECE, slope/intercept; annotate AP decrease from ties.

5. **F5 — Review-capacity frontier `[P/O]`**
   - 0.1%, 0.25%, 0.5%, 1%, 2%, 5% review budgets.
   - Fraud capture, legitimate friction, review precision.

6. **F6 — Frozen-threshold temporal stability `[P]`**
   - unchanged threshold across contiguous temporal windows.
   - Capture and friction as separate panels or coordinated plots.

7. **F7 — Quality–size–portability Pareto `[C/S]`**
   - compact MLP vs portable XGBoost; source bytes, Core ML bytes, AP/Brier/ECE.
   - No physical-device latency claim.

8. **F8 — Privacy–utility–systems frontier `[C/S]`**
   - epsilon vs AP/Brier/ECE; annotate DP-only and DP+SecAgg matched points; wall-clock ratio as systems overlay.

## Secondary figures

9. **F9 — FP/FN regime heatmap `[P]`**
   - missing-heavy, late-period, high-TransactionAmt, disagreement, rare-category, high-drift cohorts.

10. **F10 — Drift and attribution drift `[P]`**
    - feature distribution shift beside change in mean absolute XGBoost contributions.

11. **F11 — Novelty-only FN recovery `[O]`**
    - incremental fraud recovery vs additional legitimate reviews across frozen novelty budgets.

12. **F12 — External method validation `[E]`**
    - within-OpenML model ordering with prevalence baseline/lift, not cross-dataset AP comparison.

13. **F13 — Federated IID vs non-IID behavior `[C/S]`**
    - global AP plus client dispersion/worst supported client.

14. **F14 — Monitoring signal availability under hypothetical label delay `[O]`**
    - pre-label signals vs label-dependent metrics.

15. **F15 — Reproducibility and CI architecture `[S]`**
    - Ubuntu/Windows/macOS hosted CI + private ephemeral Full Evidence runner + sealed runtime.

## Core tables

1. **T1 — Evidence comparability matrix**
2. **T2 — Dataset / provenance / evidence-class summary**
3. **T3 — FULL / EDGE / MIN feature-contract summary**
4. **T4 — Canonical V5 controlled EDGE results**
5. **T5 — V7 calibration closure**
6. **T6 — Matched review-capacity frontier**
7. **T7 — Temporal threshold-stability summary**
8. **T8 — FP/FN taxonomy summary**
9. **T9 — Deployment frontier**
10. **T10 — Formal RDP / SecAgg systems table**
11. **T11 — External OpenML validation**
12. **T12 — Fail-closed incident / repair table**
13. **T13 — Final CI/reproducibility closure**
14. **T14 — Supported vs prohibited claims**
15. **T15 — Future-work priorities by evidence-strength gain**

## Rendering rules

- Every figure/table must carry `[C]`, `[P]`, `[O]`, `[E]`, and/or `[S]` evidence labels.
- Cross-generation graphics must state whether they are canonical comparison, descriptive cross-generation post-hoc, or systems comparison.
- Do not place V4 FULL and V5 EDGE AP bars on one axis without an explicit non-comparability annotation.
- Do not place IEEE-CIS and OpenML raw AP values on one ranking chart.
- Use confidence intervals for primary model comparisons where sealed uncertainty is available.
- Use support labels and suppression markers for sliced analyses.
- Operational scenario plots must visibly state `NOT_PRODUCTION_THRESHOLD_RECOMMENDATION` where appropriate.
