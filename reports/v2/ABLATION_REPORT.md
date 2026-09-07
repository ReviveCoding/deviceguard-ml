# DeviceGuard-v2 Ablation Report

The selected development-only variant is `deviceguard_v2_minus_isolation`
with components `supervised, kmeans, autoencoder, velocity, confirmed_history, model_disagreement`. Fusion
models were trained on VALIDATION rows, calibrated on CALIBRATION rows, and
thresholded on POLICY rows before qualification evaluation. Graph was excluded
because learned development entity embeddings do not transfer to independently
generated locked identities.

| model | average_precision | primary_fraud_capture | primary_novel_capture | primary_legitimate_friction | calibrator |
|---|---|---|---|---|---|
| deviceguard_v2_minus_confirmed_history | 0.1741 | 0.1388 | 0.0081 | 0.0007 | beta |
| deviceguard_v2_minus_velocity | 0.1410 | 0.2010 | 0.1220 | 0.0106 | beta |
| deviceguard_v2_full | 0.0989 | 0.2218 | 0.1951 | 0.0121 | beta |
| deviceguard_v2_minus_autoencoder | 0.0953 | 0.3048 | 0.4268 | 0.0141 | beta |
| deviceguard_v2_minus_kmeans | 0.0932 | 0.2023 | 0.1301 | 0.0121 | beta |
| deviceguard_v2_minus_isolation | 0.0930 | 0.2568 | 0.2846 | 0.0125 | beta |
| deviceguard_v2_minus_all_anomaly | 0.0636 | 0.2840 | 0.3130 | 0.0191 | platt |

![Ablation](figures/deviceguard_ablation.png)
