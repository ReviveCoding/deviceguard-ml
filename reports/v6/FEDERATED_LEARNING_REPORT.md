# Federated Learning Report

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

All clients are `SYNTHETIC_CLIENT_PARTITIONS`, not people, phones, devices, Wallet users, or Apple users. Flower 1.30 Message API `FedAvg` was qualified; deterministic weighted FedAvg used frozen partitions.

- `IID_LIKE`, noise 0.0: AP 0.1500, Brier 0.1843, ECE 0.3685, median supported client AP 0.150212846820918, worst supported client AP 0.10856409088414372.
- `NON_IID_TEMPORAL_CATEGORY`, noise 0.0: AP 0.1120, Brier 0.1783, ECE 0.3596, median supported client AP 0.04120899421167317, worst supported client AP 0.021375339586965286.
- `NON_IID_TEMPORAL_CATEGORY`, noise 0.5: AP 0.1027, Brier 0.1573, ECE 0.3270, median supported client AP 0.03334385538433707, worst supported client AP 0.014733852872883086.
- `NON_IID_TEMPORAL_CATEGORY`, noise 1.0: AP 0.0948, Brier 0.2663, ECE 0.3735, median supported client AP 0.030469204413738307, worst supported client AP 0.015191777728401731.
- `NON_IID_TEMPORAL_CATEGORY`, noise 1.5: AP 0.0698, Brier 0.2435, ECE 0.2708, median supported client AP 0.01844509905312467, worst supported client AP 0.012633561161889437.

IID-like AP was 0.1500; non-IID AP was 0.1120.
