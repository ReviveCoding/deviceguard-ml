# Results Analysis

The Open-Core release decision is `BLOCK_DEPLOYMENT`. DeviceGuard-Hybrid did
what its anomaly components were intended to do, but not within the frozen
customer-friction constraint.

On 99,233 locked simulated transactions, DeviceGuard AP was 0.1400 versus
0.1420 for XGBoost. The paired day-block AP difference was -0.00193 with a 95%
bootstrap interval of [-0.01589, 0.01083], so the rank-quality evidence does not
establish superiority. DeviceGuard ROC AUC was 0.6770 versus 0.5234, and recall
at 1% FPR was 0.1729 versus 0.1543. Platt-calibrated DeviceGuard Brier was
0.00815 and adaptive ECE 0.00320.

At the frozen policy threshold, DeviceGuard captured 28.31% of fraud versus
11.83% for the calibrated XGBoost path. Known-family capture was 31.95% versus
16.97%; controlled novel-family capture was 19.92% versus 0%. That benefit came
with 3.50% legitimate friction, over three times the frozen 1.10% maximum.
XGBoost produced only 0.018% friction at the same numerical threshold, which
also shows why thresholds are not portable across differently shaped score
distributions.

Adaptive amount/distance mimicry reduced DeviceGuard capture by 3.94 percentage
points, within the 20-point gate. Increasing the semi-synthetic label delay
from 0 to 14 days reduced AP from 0.1451 to 0.1371 and capture from 30.63% to
22.51%. Weekly AP ranged from 0.1098 to 0.2079. These variations justify
window-level reporting.

Anomaly models alone were weak on validation: KMeans AP 0.00567, Isolation
Forest 0.01147, and autoencoder 0.00672. Their value appeared through fusion,
especially for controlled novel mechanisms; they are not independently useful
fraud classifiers here. Distillation improved EDGE logistic AP from 0.0564 to
0.0651 but remained far below tree models.

FULL/EDGE/MIN logistic AP was 0.0661/0.0564/0.0168. The large MIN loss rejects
the idea that the smallest contract is free. GPU CatBoost replicate AP differed
by 0.00652, consistent with documented nondeterminism.

All seven Pandas/Polars/DuckDB/Spark/Ray parity paths matched 99,233 rows,
rankings, top-1% membership, and scores within 1.11e-16. The timings include
startup and same-machine cache effects, so they are engineering measurements,
not general speed rankings. Warmed five-repeat batched MLP inference found FP16
smaller than FP32 (6,209 vs 9,345 bytes) but slower on this source CUDA path;
INT8 reduced AP to 0.0710. None are Apple-device measurements.

Both the compact MLP ML Program and XGBoost tree ensemble exported on Linux.
Core ML runtime, Neural Engine placement, and physical-device latency remain
blocked. Post-locked exploratory retraining found the hybrid trigger had the
best mean weekly logistic AP (0.1393) with seven retrains; drift-only triggered
none because measured PSI stayed below 0.2.

At a customer review capacity of 100 customers per simulated day, mean CP@100
was 0.0602 for DeviceGuard and 0.0325 for XGBoost. Offline TreeSHAP ranked
amount deviation, terminal history, amount, and distance most strongly;
permutation importance confirmed amount deviation and amount but not every
TreeSHAP ranking. These are associative diagnostics rather than causal reasons.

![Locked precision-recall](reports/figures/locked_pr_curves.png)

![Known and novel capture](reports/figures/known_novel_capture.png)

![Release gates](reports/figures/release_gates.png)

![Customer review capacity](reports/figures/cp_at_100.png)

![TreeSHAP](reports/figures/tree_shap.png)
