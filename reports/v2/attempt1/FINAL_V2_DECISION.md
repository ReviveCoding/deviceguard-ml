# Final v2 Decision

Decision: **`RETAIN_XGBOOST`**.

The v1 result remains immutable at tag `v1-open-core-locked` with decision
`BLOCK_DEPLOYMENT`. v2 used new seeds, a new freeze manifest, model-specific
calibrators, model-specific thresholds, and a new locked stream.

The selected model is `xgboost`. The frozen 1% policy target produced
13.93% fraud capture, 0.00%
controlled-novel capture, 0.04% observed
legitimate friction, and AP 0.1309. These are
offline simulated measurements.

The compact graph teacher achieved development candidate-selection AP
0.0775; it was not eligible for independent-identity
locked selection. IEEE-CIS and TabPFN-3 are blocked on user-controlled access.
Core ML runtime and physical Apple-device measurements remain external.

| model | temporal_integrity | friction_gate | calibration_gate | artifact_gate | fraud_capture | novel_capture | legitimate_friction | average_precision |
|---|---|---|---|---|---|---|---|---|
| xgboost | PASS | PASS | PASS | PASS | 0.1393 | 0.0000 | 0.0004 | 0.1309 |
| catboost | PASS | PASS | PASS | PASS | 0.1171 | 0.0078 | 0.0077 | 0.0671 |
| ft_transformer_d128 | PASS | PASS | PASS | PASS | 0.2491 | 0.2745 | 0.0121 | 0.0847 |
| deviceguard_v2_minus_isolation | PASS | PASS | PASS | FAIL | 0.2688 | 0.3216 | 0.0072 | 0.1068 |

![Final release-gate candidates](figures/final_v2_release_gates.png)
