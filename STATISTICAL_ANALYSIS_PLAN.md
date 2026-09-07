# Statistical Analysis Plan

The confirmatory locked comparison is DeviceGuard-Hybrid versus the frozen
XGBoost baseline. H1 uses an AP noninferiority margin of -0.015. H2 uses a
novel-capture preservation margin of -0.02. H3 caps legitimate friction at
1.10%. H4 caps EDGE versus FULL AP loss at 0.02. H5 caps adaptive ECE at 0.03.
H6 caps adaptive capture degradation at 0.20. H7 caps the locally measured
package at 15 MB. These margins are recorded in `FREEZE_MANIFEST.json`.

Point metrics operate on transactions, but uncertainty resamples entire days.
The paired AP difference uses 500 day-block bootstrap replicates with common
resamples for candidate and baseline. Weekly windows report dispersion and the
worst period. CatBoost inference is replicate-level because GPU summation is
nondeterministic.

No multiplicity-adjusted family was needed for the single frozen promotion
decision: gates are conjunctive and any critical failure blocks promotion.
Future prespecified multi-comparator tests would use Holm adjustment; broad
slice discovery would use BH-FDR and remain exploratory. The post-locked
retraining study is descriptive and cannot rescue a failed E30 gate.
