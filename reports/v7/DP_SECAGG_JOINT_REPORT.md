# Joint DP + SecAgg+

Matched baseline, DP-only, SecAgg+-only, and joint runs used the same initial state, 20 partitions, five rounds, full-population sampling, and local settings.

| Design | SecAgg/base wall ratio | Joint/DP wall ratio | DP epsilon | Joint epsilon |
|---|---:|---:|---:|---:|
| IID_LIKE | 1.0232 | 1.2546 | 5.377728 | 5.377728 |
| NON_IID_TEMPORAL_CATEGORY | 1.1784 | 1.1775 | 5.377728 | 5.377728 |

DP and joint epsilon are identical because secure aggregation does not alter the Gaussian DP event ledger. Utility, privacy, and systems costs are reported separately. Model payload bytes are measured; SecAgg protocol wire bytes were not exposed and are not invented.
