# DeviceGuard-ML V7 executive summary

Evidence class: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. This is neither a virgin holdout nor prospective validation.

V7 closes calibration, static portability, formal synthetic-partition DP accounting,
actual Flower SecAgg+, their joint execution, and external public method validation.

| Model | AP | ROC-AUC | Brier | ECE | Capture | Friction | Review precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6_compact_raw | 0.166082 | 0.759211 | 0.075590 | 0.142876 | 0.083597 | 0.007125 | 0.313559 |
| v7_compact_calibrated | 0.152015 | 0.759444 | 0.033624 | 0.002476 | 0.095798 | 0.008392 | 0.307692 |
| v7_xgboost_coreml_compat_calibrated | 0.180702 | 0.762914 | 0.033123 | 0.001462 | 0.095346 | 0.006087 | 0.378815 |

Compact isotonic calibration changed Brier from 0.075590 to
0.033624 and ECE from 0.142876 to 0.002476.
The portable XGBoost candidate was selected before locked readout under the frozen
deployment rule. Core ML runtime remains `BLOCKED_EXTERNAL_MACOS_REQUIRED`.

Formal RDP results at delta 1e-5: noise=1: epsilon=12.301691, noise=2: epsilon=5.377728, noise=4: epsilon=2.451506, noise=8: epsilon=1.143151. Actual SecAgg+ aggregation completed
in the qualification and all four matched secure runs. SecAgg+ itself supplies no epsilon.

External OpenML 42175 v1 used chronological validation; it is a separate
`EXTERNAL_PUBLIC_METHOD_VALIDATION`, not direct IEEE feature transfer.
