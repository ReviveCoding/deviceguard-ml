# DeviceGuard-v2 Ablation Report

The selected development-only variant is `deviceguard_v2_minus_isolation`
with components `supervised, kmeans, autoencoder, velocity, confirmed_history, model_disagreement`. Fusion
models were trained on VALIDATION rows, calibrated on CALIBRATION rows, and
thresholded on POLICY rows before qualification evaluation. Graph was excluded
because learned development entity embeddings do not transfer to independently
generated locked identities.

| model | average_precision | primary_fraud_capture | primary_novel_capture | primary_legitimate_friction | calibrator |
|---|---|---|---|---|---|
| deviceguard_v2_minus_confirmed_history | 0.0898 | 0.1590 | 0.0685 | 0.0024 | isotonic |
| deviceguard_v2_minus_isolation | 0.0879 | 0.2471 | 0.3059 | 0.0094 | isotonic |
| deviceguard_v2_minus_kmeans | 0.0800 | 0.2023 | 0.1872 | 0.0079 | isotonic |
| deviceguard_v2_minus_autoencoder | 0.0775 | 0.2182 | 0.1872 | 0.0098 | isotonic |
| deviceguard_v2_minus_all_anomaly | 0.0756 | 0.2081 | 0.1826 | 0.0091 | isotonic |
| deviceguard_v2_full | 0.0631 | 0.2240 | 0.2055 | 0.0102 | isotonic |
| deviceguard_v2_minus_velocity | 0.0624 | 0.2225 | 0.2009 | 0.0107 | isotonic |

![Ablation](figures/deviceguard_ablation.png)
