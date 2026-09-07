# External Model Comparison

| Model | Contract | AP | Recall@1%FPR | Capture@1% policy | Observed friction | Calibrator |
|---|---:|---:|---:|---:|---:|---|
| XGBoost (FULL) | IEEE_FULL | 0.5798 | 0.5152 | 0.5282 | 1.1281% | beta |
| CatBoost (FULL) | IEEE_FULL | 0.5400 | 0.4634 | 0.4738 | 1.1008% | platt |
| FT-Transformer (EDGE) | IEEE_EDGE | 0.1729 | 0.1360 | 0.1313 | 0.9505% | platt |
| TabM-mini (EDGE) | IEEE_EDGE | 0.1677 | 0.1114 | 0.1224 | 1.1144% | platt |
| TabM (EDGE) | IEEE_EDGE | 0.1663 | 0.1077 | 0.1177 | 1.0910% | platt |
| Logistic (MIN) | IEEE_MIN | 0.1176 | 0.0690 | 0.0575 | 0.8783% | beta |
| Rules (MIN) | IEEE_MIN | 0.0375 | 0.0126 | 0.0162 | 1.1320% | platt |

XGBoost is the anchor and winner. CatBoost has slightly higher ROC-AUC but materially lower AP and matched-friction capture; the paired AP interval excludes zero against CatBoost. Modern neural models did not become competitive with FULL tree ensembles in this protocol. FT-Transformer is the strongest EDGE model, but architecture and feature contract are confounded, so this is not a pure feature-ablation claim. TabPFN is excluded from the numeric ranking because official weight-license acceptance failed.
