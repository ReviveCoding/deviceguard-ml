# IEEE-CIS Results

Protocol: `deviceguard-v4-authorized-external-20260907-r2`. Freeze B SHA-256: `e007eefa3fb1db50703531b9dc465f927613c502d9b2049d091bb31d0d577000`. The first readout attempt was preserved after a systems-timing dependency defect; r2 performed a fresh, separate locked readout without changing scientific bundles.

| Model | Contract | AP | Recall@1%FPR | Capture@1% policy | Observed friction | Calibrator |
|---|---:|---:|---:|---:|---:|---|
| XGBoost (FULL) | IEEE_FULL | 0.5798 | 0.5152 | 0.5282 | 1.1281% | beta |
| CatBoost (FULL) | IEEE_FULL | 0.5400 | 0.4634 | 0.4738 | 1.1008% | platt |
| FT-Transformer (EDGE) | IEEE_EDGE | 0.1729 | 0.1360 | 0.1313 | 0.9505% | platt |
| TabM-mini (EDGE) | IEEE_EDGE | 0.1677 | 0.1114 | 0.1224 | 1.1144% | platt |
| TabM (EDGE) | IEEE_EDGE | 0.1663 | 0.1077 | 0.1177 | 1.0910% | platt |
| Logistic (MIN) | IEEE_MIN | 0.1176 | 0.0690 | 0.0575 | 0.8783% | beta |
| Rules (MIN) | IEEE_MIN | 0.0375 | 0.0126 | 0.0162 | 1.1320% | platt |

The external decision is **CONFIRM_XGBOOST**. XGBoost is best with AP 0.5798, Recall@1%FPR 0.5152, and fraud capture 0.5282 at observed locked legitimate friction 1.1281%. Thresholds were model-specific and learned on POLICY, so temporal drift can move locked friction away from exactly 1%.

CatBoost minus XGBoost AP is -0.0398, with a 95% paired contiguous-time-block interval [-0.0524, -0.0275]. This establishes XGBoost's advantage under the prespecified rule. The result does not establish Apple production impact or device latency.

Prediction arrays remain under the runtime root. Every result record binds its role, input hash, freeze hash, and prediction SHA-256. In prediction NPZ files, the legacy key `transaction_id` contains the zero-based qualified source-row index used for deterministic label alignment; it is not the IEEE TransactionID value.
