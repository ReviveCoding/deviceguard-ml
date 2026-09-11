# Mix-Shift Decomposition

**POSTHOC_DIAGNOSTIC_ONLY**

Canonical V5 decision = **INCONCLUSIVE_EDGE**. Canonical distillation decision = **INCONCLUSIVE_DISTILLATION**. This report is descriptive/exploratory and does not modify either decision. Transaction amount is neither assigned a currency nor interpreted as loss.

| family | observed_late_minus_early_capture | composition_component | within_slice_component | residual_due_to_unsupported_or_normalization | supported_slice_count |
| --- | --- | --- | --- | --- | --- |
| amount_quantile_bin | -0.0335 | -0.0119 | -0.0216 | 2.082e-17 | 6 |
| ProductCD | -0.0335 | -0.008332 | -0.02516 | 2.776e-17 | 5 |
| missing_feature_count_bin | -0.0335 | -0.01327 | -0.02023 | 2.429e-17 | 2 |

The decomposition separates composition and within-slice components descriptively. Residuals expose unsupported slices/normalization; none of the components is causal.
