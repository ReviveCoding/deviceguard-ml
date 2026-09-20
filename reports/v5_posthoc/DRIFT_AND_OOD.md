# Drift and OOD evidence boundary

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

The validated operational diagnostics compare **POLICY** with `LOCKED_FUTURE_V5`. They do not use FIT as reference. The largest normalized Wasserstein statistic is `dist1` = 0.720859 (POLICY-reference PSI 0.002036, missing-rate change 2.965%). The largest categorical Jensen–Shannon divergence is `card1` = 0.096454; its unseen-category rate is 5.547%. These are descriptive feature-distribution signals; the legacy severity label is an internal rule. FIT-reference drift, FIT P1–P99 numeric OOD bands, novelty counts, and OOD performance are `BLOCKED_MISSING_ROW_LEVEL_EVIDENCE`.

**Label-free early warning:** schema, missingness, unseen categories, feature/score drift, review volume, and GPU/runtime health. **Label-available monitoring:** AP, capture, legitimate friction, review yield, Brier/ECE, and FP/FN concentration after the outcome window matures. No attribution was recomputed; existing CatBoost attribution is retained as a non-causal diagnostic.
