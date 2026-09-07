# Interview Brief

The problem was to test whether a compact edge-style fraud model could add
novelty signal without sacrificing temporal integrity, calibration, or customer
friction. I used a pinned public Fraud Detection Handbook simulator design and
separate controlled extensions because Kaggle credentials were unavailable.

XGBoost CUDA was the strongest supervised baseline. DeviceGuard-Hybrid fused
its score with KMeans distance, Isolation Forest, autoencoder error, velocity,
and confirmed-history risk. The anomaly models were poor alone, but fusion
improved development AP and qualification novel capture enough to enter locked
evaluation.

I did not select DeviceGuard. In locked future data it caught 19.9% of
controlled novel fraud versus none for XGBoost and doubled overall capture, but
legitimate friction rose to 3.50% against a frozen 1.10% gate. Locked AP was
also statistically indistinguishable. The largest negative result is that
useful novelty signal did not transfer to a stable friction-constrained policy.

The privacy trade-off was explicit: FULL/EDGE/MIN logistic AP fell from
0.0661 to 0.0564 to 0.0168. DP was applied only to contribution-bounded
aggregate telemetry over stable simulated customer identities. The GPU/system
work separated training qualification from deployment: CUDA paths passed, but
FP16 was smaller without being faster in warmed batch inference, and local
Spark/Ray timings were dominated by startup/caching.

Temporal validation used event/observation/label-available times, strict
past-only state, future-mutation tests, five delay settings, nine weekly
windows, and paired day-block bootstrap. For production, I would require an
authorized realistic dataset, a new frozen policy-transfer protocol, monitored
score-specific thresholds, legal/privacy review, Core ML parity on macOS, and
measured physical-device latency/memory/compute-unit evidence.
