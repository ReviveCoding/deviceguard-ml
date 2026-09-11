# DeviceGuard-ML V7 canonical status

Canonical technical work is complete and awaiting canonical quality gates/tagging.

| Model | AP | ROC-AUC | Brier | ECE | Capture | Friction | Review precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6_compact_raw | 0.166082 | 0.759211 | 0.075590 | 0.142876 | 0.083597 | 0.007125 | 0.313559 |
| v7_compact_calibrated | 0.152015 | 0.759444 | 0.033624 | 0.002476 | 0.095798 | 0.008392 | 0.307692 |
| v7_xgboost_coreml_compat_calibrated | 0.180702 | 0.762914 | 0.033123 | 0.001462 | 0.095346 | 0.006087 | 0.378815 |

Formal DP: noise=1: epsilon=12.301691, noise=2: epsilon=5.377728, noise=4: epsilon=2.451506, noise=8: epsilon=1.143151. Actual SecAgg+ and joint DP+SecAgg+ completed. External OpenML
42175 v1 validation completed. Dashboard and operational diagnostics are post-canonical.

- `XCODE_COMPILE = BLOCKED_EXTERNAL`
- `COREML_RUNTIME = BLOCKED_EXTERNAL_MACOS_REQUIRED`
- `PHYSICAL_APPLE_DEVICE = BLOCKED_EXTERNAL`
- `NEURAL_ENGINE = BLOCKED_EXTERNAL`
