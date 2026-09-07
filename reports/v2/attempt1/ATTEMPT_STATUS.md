# v2 Attempt 1 Status

Status: `INVALID_MATCHED_FRICTION_PROTOCOL`

This run was frozen and read exactly once. Its outcomes are preserved as a
negative protocol result and are not used to tune or claim the replacement
protocol.

The post-readout audit found that the selected isotonic calibrator reduced the
XGBoost POLICY scores to 17 unique values. Every target from 0.1% through 2%
therefore received the same threshold and only 0.0282% POLICY friction. The
experiment did not deliver the prespecified matched operating constraints.

The freeze SHA-256 is
`44691e428e90ae105b16f1e4f9dce6465f9c396c995c89c10fa09a6afa14f78e`.
The final-result SHA-256 is
`be7a07947c5ee98a47eb7ac6cafa09bb40f76167a7508dd5aabf253419262a25`.
The archived locked-prediction SHA-256 is
`bb0868e9a9e524f01a5b62c59e44237c45fb288fbc15f15f3f0fc10012ffd46d`.

Runtime evidence is preserved under
`/home/bjw-0/.local/share/deviceguard-ml-runtime/archive/deviceguard-v2-attempt1-isotonic-underfill`.

The replacement protocol uses new development, qualification, and locked seeds.
Its only methodology change is prespecified before generation: out-of-sample
calibrator selection plus a score-resolution/budget-utilization gate, verified
on POLICY before freeze.
