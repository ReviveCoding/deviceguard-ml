# Data-quality contract

Required checks cover schema, exact 14-feature order, row alignment, missingness,
nonfinite values, FIT-range violations, unseen categories, numeric quantile shifts, and
score-distribution shifts. Machine-readable results are in
`artifacts/v7_ops/DATA_QUALITY_CONTRACT.json`, `feature_data_quality_drift.parquet`,
`rolling_data_monitoring.parquet`, and `monitoring_alerts.parquet`.

Each metric is independently mapped through its exact frozen thresholds:

| Metric | WATCH | INVESTIGATE | ESCALATE |
|---|---:|---:|---:|
| `development_range_violation_rate` | 0.001 | 0.010 | 0.050 |
| `missingness_absolute_change` | 0.010 | 0.030 | 0.100 |
| `numeric_quantile_normalized_shift` | 0.100 | 0.250 | 0.500 |
| `score_psi` | 0.100 | 0.200 | 0.300 |
| `unseen_category_rate` | 0.001 | 0.010 | 0.050 |

Old alert counts: `{'ESCALATE': 0, 'INFO': 105, 'INVESTIGATE': 3, 'WATCH': 10}`.
Corrected alert counts: `{'INFO': 118, 'WATCH': 7, 'INVESTIGATE': 5, 'ESCALATE': 16}`.
Feature-level status is the maximum severity only after constituent metrics are
mapped separately. Raw heterogeneous magnitudes are never aggregated.

Alert levels are `INFO`, `WATCH`, `INVESTIGATE`, and `ESCALATE`. These are internal
diagnostics—not Apple or industry standards. An alert requires evidence review; it is
not an automated stop, rollback, or causal attribution.
