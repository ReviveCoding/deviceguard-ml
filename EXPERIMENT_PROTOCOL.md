# Experiment Protocol

The lifecycle is PILOT, DEVELOPMENT, CANDIDATE_SELECTION, FROZEN,
LOCKED_EVALUATION, ANALYSIS, CLOSED. Development roles are temporal: 45% FIT,
11% VALIDATION, 11% CALIBRATION, 11% POLICY, and the final 22%
CANDIDATE_SELECTION. Qualification uses an independent seed with novel
mechanisms. E30 uses seed 9901 and its full generator configuration was hashed
in `FREEZE_MANIFEST.json` before generation.

FIT trains base models. VALIDATION selects the strongest supervised learner and
fits fusion. CALIBRATION fits Platt, isotonic, and beta candidates. POLICY fixes
the friction threshold. CANDIDATE_SELECTION compares finalists and freezes
hypotheses/margins. LOCKED_FUTURE is read once for E30. Post-locked retraining
analysis is labeled exploratory and cannot alter the decision.

The baseline ladder is rules, unweighted/weighted/undersampled logistic,
XGBoost CUDA, two CatBoost GPU replicates, compact CUDA MLP, and compact CUDA
GRU. KMeans, Isolation Forest, and CUDA autoencoder are evaluated alone.
DeviceGuard-Hybrid fuses the strongest supervised score, anomaly/cluster
signals, velocity, and confirmed-history risk through balanced logistic fusion.

Calibration, prior shift, friction frontiers, disagreement routing, known/novel
mechanisms, adaptive stress, 0/1/3/7/14-day label delay, weekly prequential
windows, privacy tiers, DP telemetry, backend parity, compression, export,
monitoring, retraining, and rollback are separate experiments. Every E00-E30
status is retained in the JSONL ledger.
