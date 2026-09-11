# DeviceGuard-ML V5 Operational Diagnostics — Executive Summary

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

## Outcome

The diagnostics program completed against existing frozen predictions only. It found operational variation worth monitoring, but none of these observations is a confirmatory comparison or a basis for changing V5.

## Evidence-linked highlights

- The minimum canonical-model early-to-late mean AP change was `0.0010` for `tabpfn3_edge`; all canonical-model early/late mean changes were nonnegative = `True`. Slice paths were non-monotonic, and this is not a causal effect.
- At frozen decisions, CatBoost-only and TabPFN-only cohorts contained `451` and `352` transactions, with descriptive fraud prevalence `0.3149` and `0.2983`. No ensemble was tested.
- The lowest overall Brier score in this descriptive table was `0.0331`; it is not a model-superiority claim.
- The highest-severity overall feature drift record was `dist1` at internal severity `ESCALATE`. Internal labels are not universal thresholds.
- CatBoost's largest mean-|SHAP| feature on the frozen sample was `TransactionAmt`. Attribution is not causality.

## Claim boundary

All findings are DESCRIPTIVE_POSTHOC, EXPLORATORY_POSTHOC, OPERATIONAL_WHAT_IF, or V6_HYPOTHESIS. The public IEEE-CIS temporal reanalysis is not a new unseen holdout and does not describe Apple systems.
