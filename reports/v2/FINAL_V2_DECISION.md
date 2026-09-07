# Final v2 Decision

Decision: **`RETAIN_XGBOOST`**.

The v1 result remains immutable at tag `v1-open-core-locked` with decision
`BLOCK_DEPLOYMENT`. v2 used new seeds, a new freeze manifest, model-specific
calibrators, model-specific thresholds, and a new locked stream.

The selected model is `xgboost`. The frozen 1% policy target produced
18.20% fraud capture, 0.82%
controlled-novel capture, 0.90% observed
legitimate friction, and AP 0.1715. These are
offline simulated measurements.

The best pre-frozen advanced challenger was `ft_transformer_d64`. It improved
matched-policy capture over XGBoost by 2.06%
(95% CI 0.24% to
3.92%), but its AP difference was
-0.0121 (95% CI
-0.0329 to 0.0078);
the interval did not establish the frozen AP noninferiority margin. DeviceGuard-v2
improved capture by 12.14% but lost AP by
0.0737 and exceeded the 15 MB artifact gate. These
conjunctive results retain XGBoost rather than promoting a point estimate.

The compact graph teacher achieved development candidate-selection AP
0.0926; it was not eligible for independent-identity
locked selection. IEEE-CIS and TabPFN-3 are blocked on user-controlled access.
Core ML runtime and physical Apple-device measurements remain external.

The separate same-seed frozen distillation supplement established a positive
distillation AP effect; it is secondary evidence and did not reopen this decision.

| model | temporal_integrity | friction_gate | calibration_gate | artifact_gate | fraud_capture | novel_capture | legitimate_friction | average_precision |
|---|---|---|---|---|---|---|---|---|
| xgboost | PASS | PASS | PASS | PASS | 0.1820 | 0.0082 | 0.0090 | 0.1715 |
| catboost | PASS | PASS | PASS | PASS | 0.1808 | 0.0082 | 0.0082 | 0.1486 |
| ft_transformer_d64 | PASS | PASS | PASS | PASS | 0.2027 | 0.0700 | 0.0054 | 0.1595 |
| deviceguard_v2_minus_isolation | PASS | PASS | PASS | FAIL | 0.3034 | 0.3580 | 0.0128 | 0.0978 |

![Final release-gate candidates](figures/final_v2_release_gates.png)
