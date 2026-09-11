# V6 Hypotheses — New Untouched Evaluation Required

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

Every item below is a V6_HYPOTHESIS, not a tested V5 result.

| Observation | Proposed intervention | Prespecified evaluation and untouched data | Success metric | Failure criterion |
|---|---|---|---|---|
| CatBoost/TabPFN frozen decisions show complementary cohorts | Train a governed score/decision ensemble | Specify weights using new development data; evaluate once on a new later untouched window | paired block-bootstrap AP and capture gains with friction controlled | primary intervals include zero or friction exceeds budget |
| Calibration varies across supported slices | Hierarchical slice-aware calibration with shrinkage | Fit only on a new calibration period; lock mapping before a later evaluation period | Brier/ECE improve without AP or support regression | calibration gain absent, unstable, or harms sparse slices |
| Missingness groups have different descriptive behavior | Add missingness-aware indicators/model branch | Prespecify fields on new development data and test on untouched future data | supported-slice AP/capture and worst-slice calibration | no robust worst-slice gain or overall degradation |
| Count and transaction-amount capture differ | Optimize a value-sensitive objective under friction constraints | Define non-currency amount utility before training and use a new untouched window | amount capture plus count capture guardrail | amount gain fails or count/friction guardrails fail |
| Temporal/drift indicators vary | Drift-triggered recalibration or temporal adaptation | Predefine trigger/action on new development stream; evaluate prospectively after trigger | post-trigger Brier/capture with stable legitimate friction | trigger is noisy or action fails prospective guardrails |
| Model-specific error cohorts exist | Route selected disagreements to specialized review | Define routing using new development labels; test queue performance prospectively | fraud per 1,000 reviews and queue SLA | no yield gain or capacity/SLA breach |
| Edge attribution/drift highlights information constraints | Add prespecified transaction-time edge features | Acquire legitimate deployable features; freeze contract before untouched evaluation | AP/capture and calibration across supported slices | no paired gain or deployability/privacy guardrail failure |
