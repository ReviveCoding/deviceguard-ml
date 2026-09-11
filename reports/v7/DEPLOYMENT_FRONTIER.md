# Deployment frontier

| Candidate | Source bytes | Static Core ML bytes | Canonical AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| calibrated compact | 44,605 | governed V6 compact package + scalar contract | 0.152015 | 0.033624 | 0.002476 |
| XGBoost-compatible | 4959876 | 2724806 | 0.180702 | 0.033123 | 0.001462 |

The frozen pre-readout deployment rule selected
`xgboost_coreml_compat_v7`. The compact option remains
far smaller. The isotonic mapping is kept as a separately governed scalar calibration and
policy contract; no cosmetic combined Core ML pipeline is fabricated.
