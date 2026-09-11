# Data-quality contract

Required checks cover schema, exact 14-feature order, row alignment, missingness,
nonfinite values, FIT-range violations, unseen categories, numeric quantile shifts, and
score-distribution shifts. Machine-readable results are in
`artifacts/v7_ops/DATA_QUALITY_CONTRACT.json`, `feature_data_quality_drift.parquet`,
`rolling_data_monitoring.parquet`, and `monitoring_alerts.parquet`.

Alert levels are `INFO`, `WATCH`, `INVESTIGATE`, and `ESCALATE`. The thresholds were
frozen before derived results and are internal diagnostics—not Apple or industry
standards. An alert requires evidence review; it is not an automated stop, rollback,
or causal attribution.
