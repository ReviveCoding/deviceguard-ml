# Privacy-Preserving On-Device Transaction Fraud Intelligence under Temporal Drift, Adaptive Fraud, Delayed Labels, and Resource Constraints

## Abstract

This independent study evaluates whether a privacy-minimized edge-style fraud
system can improve controlled emerging-fraud detection while satisfying
separate quality, friction, calibration, robustness, privacy, systems, and
deployability gates. It uses 245,749 transactions generated from a pinned open
Fraud Detection Handbook simulator design plus documented extensions. Strong
supervised, anomaly, temporal, fusion, calibration, delay, policy, privacy,
systems, compression, and lifecycle experiments ran on one CUDA GPU. In locked
future data, DeviceGuard-Hybrid increased controlled novel-fraud capture from
0% to 19.9% but produced 3.50% legitimate friction against a frozen 1.10%
maximum. The final decision is `BLOCK_DEPLOYMENT`.

## Executive Summary

XGBoost CUDA was the strongest supervised baseline. A compact logistic fusion
of XGBoost, cluster distance, Isolation Forest, autoencoder error, velocity,
and confirmed-history state qualified for locked evaluation. Locked AP was
0.1400 versus 0.1420 for XGBoost, with a paired day-block difference interval
crossing zero. DeviceGuard improved known and controlled novel capture, passed
calibration and adaptive-degradation gates, and exported structurally to Core
ML components. Its policy did not transfer: the legitimate-friction gate
failed, which independently blocks promotion. Kaggle validation and physical
Apple runtime remain external work.

## 1. Problem and Product Context

Transaction fraud is a rare-event ranking problem embedded in a decision
policy. A useful system must find fraud while controlling customer friction and
review load. On-device or edge constraints add a second problem: minimize
features, state, model size, and runtime without treating privacy or deployment
as synonyms for model quality. This study keeps those dimensions independent.

## 2. Desktop Study

The design follows the Fraud Detection Handbook's temporal-delay and review
capacity framing, NIST guidance for explicit DP privacy units/contribution
bounds, official GPU interfaces, and Apple's documented distinction between
Linux conversion and macOS prediction. Full sources and interpretations are in
`DESKTOP_STUDY.md` and `SOURCE_LEDGER.md`.

## 3. Fraud Threat Model

Known mechanisms cover compromised terminals, amount tails, and velocity
bursts. Frozen novel mechanisms cover low-and-slow behavior and behavior
switches. Adaptive stress makes amounts more normal and reduces distance
novelty. These are defensive generator controls, not instructions or claims
about real fraud tactics. The main protected outcome is a low-friction offline
decision.

## 4. Evidence Domains

The official source was pinned at commit `81cf7d1`. Development has 146,516
simulated transactions and 0.566% fraud. Qualification has 72,840 rows and
controlled novel mechanisms. Locked future has 99,233 rows and 0.869% fraud.
All raw/curated datasets remain in WSL-native storage; manifests and compact
evidence are in Git. IEEE-CIS and Sparkov were not accessed.

## 5. Experimental Governance

Runs progress from PILOT through CLOSED. `RUN_STATE.json`, append-only ledgers,
the claim ledger, and the freeze manifest bind protocol identity and artifacts.
The locked seed/configuration, feature hash, finalist, calibrator, policy, and
hypothesis margins were written before locked generation. A reporting bug was
repaired without GPU retraining; the recovery record remains visible.

## 6. Temporal and Label-Time Semantics

Rows contain event, observed, and label-available times. Confirmed history may
use label j only when its availability is strictly earlier than event i.
Features use stable event ordering and past-only aggregates. Tests mutate all
future amounts/labels and require exact past-feature equality; a boundary test
excludes labels available exactly at the current event.

## 7. Data Engineering

The pipeline writes compressed Parquet and analyzes it through pandas, Polars,
DuckDB, Spark, and Ray. Data QA checks unique transaction IDs, monotonic event
time, schema, missingness, and prevalence. The source's timestamp precision
initially exposed a Spark 3.5 Parquet incompatibility; a numeric parity contract
resolved it without changing model semantics.

![Simulated prevalence](figures/fraud_prevalence_time.png)

## 8. Feature Contracts and Privacy

FULL has 20 generated/local-history values, EDGE 14 plausible decision-time
values, and MIN five. IDs and targets are excluded. Logistic AP on candidate
selection was 0.0661, 0.0564, and 0.0168 respectively. This quantifies an
accuracy cost to minimization without claiming a legal privacy score.

![Privacy frontier](figures/privacy_frontier.png)

## 9. Baseline Models

Candidate-selection AP was 0.2383 for XGBoost, 0.2345/0.2280 for two CatBoost
GPU fits, 0.1265 for compact MLP, 0.1012 for GRU, and 0.0841 for unweighted
logistic. A simple rule reached AP 0.1771, emphasizing that generated known
mechanisms can reward transparent rules. XGBoost was frozen as supervised
baseline.

## 10. Clustering, Anomaly, and Temporal Models

Stand-alone validation AP was 0.00567 for KMeans distance, 0.01147 for
Isolation Forest, and 0.00672 for autoencoder reconstruction. They are not
credible fraud classifiers alone. GRU did not beat tree models. These negative
results constrained the fusion to a small interpretable combiner.

## 11. DeviceGuard Method

DeviceGuard-Hybrid is a standardized balanced logistic fusion over XGBoost
risk, KMeans distance, Isolation Forest anomaly, autoencoder error, velocity,
and confirmed-fraud history. It reached candidate AP 0.2542 and qualification
novel capture 8.24% versus 0.55% for XGBoost, satisfying eligibility margins.
Distillation raised EDGE logistic AP from 0.0564 to 0.0651 but remained weak.

## 12. Calibration and Product Decision Policy

Platt scaling minimized candidate Brier at 0.00624; beta was 0.00626 and
isotonic 0.00643. The 1% POLICY budget yielded threshold 0.0234438515. Candidate
selection at that threshold had 0.93% legitimate friction and 30.74% capture.
Scores and thresholds are model-specific and were frozen together.

![Friction frontier](figures/friction_frontier.png)

![Locked calibration](figures/locked_calibration.png)

## 13. Temporal Validation

Nine locked weekly windows had AP from 0.1098 to 0.2079. The point AP
difference DeviceGuard minus XGBoost was -0.00193. Five hundred paired
day-block bootstrap resamples gave [-0.01589, 0.01083], preserving within-day
dependence and rejecting a claim of superiority.

![Temporal performance](figures/temporal_performance.png)

## 14. Emerging Fraud

Locked known-family capture was 31.95% for DeviceGuard and 16.97% for XGBoost.
Controlled novel-family capture was 19.92% and 0%. DeviceGuard added useful
novelty sensitivity, but this result is simulator-mechanism evidence and cannot
establish performance on real new fraud.

![Known and novel fraud](figures/known_novel_capture.png)

## 15. Adaptive-Fraud Robustness

Amount mimicry and distance camouflage reduced DeviceGuard capture from 28.31%
to 24.36%, a 3.94-point degradation within the 20-point frozen gate. Labels and
transaction IDs were held fixed. This controlled stress is a sensitivity test,
not an attack recipe.

## 16. Privacy Experiments

EDGE lost 0.00972 AP versus FULL for matched logistic models, within the 0.02
margin. MIN lost 0.0492 and is not retained. Aggregate DP telemetry bounds each
stable simulated customer to one high-risk contribution per day and adds
Gaussian noise at target epsilon 2/delta 1e-6 with an Opacus RDP cross-check.

## 17. Distributed Data Systems

Pandas, Polars, DuckDB, Spark local[1/2/4], and Ray Data CPU matched 99,233
rows, scores within 1.11e-16, exact stable rankings, and top-1% decision
membership. First Spark startup took 7.21 s; subsequent local modes benefited
from JVM/cache reuse. Ray took 4.13 s including startup. This is same-machine
parity and timing, not multi-node scaling.

Daily customer review at k=100 produced mean CP@100 of 0.0602 for DeviceGuard
and 0.0325 for XGBoost.

![Backend timing](figures/backend_scale.png)

## 18. GPU and Systems Performance

E00 measured one RTX 4090 Laptop GPU with 16,376 MiB and driver 610.62.
PyTorch 2.14 CUDA/BF16, XGBoost 3.2 CUDA hist, and CatBoost 1.2.10 GPU smokes
passed. XGBoost fit in 3.31 s; CatBoost replicates in 9.71 and 3.83 s, compact
MLP in 5.08 s, GRU in 2.86 s, and autoencoder in the sequential one-GPU policy.
CatBoost AP varied by 0.00652 across fresh fits.

## 19. Compression and Core ML

Warmed five-repeat source inference found FP32/FP16/pruned/INT8 artifacts of
9,345/6,209/9,393/7,217 bytes with AP 0.0765/0.0771/0.0774/0.0710. These weak
MLP variants are not the selected model. FP16 was smaller but slower than FP32
in this batch path. Linux exports produced a 7,316-byte ML Program and
964,823-byte XGBoost tree ensemble. No Core ML prediction occurred.

![Compression frontier](figures/compression_frontier.png)

## 20. Monitoring and Lifecycle

Input PSI was low, but a fixed monitoring score's reference top-1% action rate
became 2.67% locked. The champion is XGBoost; DeviceGuard is a rejected
challenger. Training data, feature, model, calibrator, policy, and Core ML hashes
bind the registry. An injected challenger feature-hash mismatch restored the
champion deterministically.

![Drift atlas](figures/drift_atlas.png)

## 21. Statistical Analysis

The study does not treat rows as independent experiments. Temporal windows and
day-block bootstrap characterize uncertainty. CatBoost variation is measured
at fit level. Gates are conjunctive, so no weighted score can compensate for
friction failure. Post-locked analyses are clearly exploratory.

## 22. Main Results

Locked DeviceGuard AP/ROC AUC/Recall@1% FPR/Brier/adaptive ECE were
0.1400/0.6770/0.1729/0.00815/0.00320. XGBoost values were
0.1420/0.5234/0.1543/0.00809/0.00813. At the frozen threshold DeviceGuard
capture/friction was 28.31%/3.50%, while XGBoost was 11.83%/0.018%.

![Precision-recall curves](figures/locked_pr_curves.png)

## 23. Ablations

Stand-alone anomaly results act as component ablations: none has useful AP
alone. FULL to EDGE to MIN isolates privacy features. Static to delayed history
shows monotonic AP/capture degradation. Clean to adaptive stress isolates
robustness. Known to novel isolates the reason fusion qualified. A redundant
large neural fusion was not run.

## 24. Failure Analysis

The decisive F14-style policy/calibration transfer failure was action-rate
instability, even though aggregate calibration passed. F17 also appeared:
input-PSI drift triggering never retrained, missing later performance changes.
Infrastructure failures and bounded repairs remain in ledgers. The failure
taxonomy is in `FAILURE_TAXONOMY.md`.

Offline TreeSHAP ranked amount deviation, terminal history, amount, and
distance most strongly. Permutation AP decrease was largest for amount
deviation and amount; several lower-ranked features had near-zero or negative
permutation effects. This disagreement is retained, and neither method is
described as causal.

![Offline TreeSHAP](figures/tree_shap.png)

## 25. Release Qualification

G0-G3 and G5-G12/G15 pass. G4 fails. G13 physical runtime is blocked external.
G14 is set only after final software checks. Because G4 is critical,
`BLOCK_DEPLOYMENT` is final for this protocol.

![Release gates](figures/release_gates.png)

## 26. Limitations

All behavioral/model results are simulated. Novelty mechanisms reflect the
generator. There is no authorized realistic high-dimensional dataset,
production feedback, real chargeback time, demographic analysis, physical
Apple runtime, energy measurement, or multi-node cluster. Source-runtime batch
throughput does not predict mobile latency.

## 27. Future Work

Freeze a new protocol for time-adaptive friction calibration, validate it on an
authorized realistic dataset, add customer-level CP@K capacity analysis, and
measure Core ML parity/latency on physical hardware. Preserve this locked
result and treat new methods as new challengers.

## 28. Conclusion

DeviceGuard found controlled novel fraud that XGBoost missed, but did not hold
the customer-friction constraint under shift. The project succeeds by rejecting
an attractive but operationally unstable challenger and retaining explicit
evidence for why.

## Appendix A. Claim Ledger

`CLAIM_LEDGER.json` binds eight headline findings to canonical artifacts and
lists prohibited stronger claims.

## Appendix B. Experiment Matrix

`FINAL_STATUS.md` closes E00-E30. E30-CORE is scientifically complete with a
failed critical gate; E30-EXTERNAL is blocked on user credentials/terms.

## Appendix C. Dataset Manifests

`data/manifests/` records source revision, hashes, size, rows, schema, time and
entity semantics, and claim boundaries for each generated stream.

## Appendix D. Model Cards

`artifacts/model_artifacts.json`, `FREEZE_MANIFEST.json`, calibration tables,
and the lifecycle registry bind models, calibrator, policy, and exports.

## Appendix E. Reproduction Checklist

Use the frozen `uv.lock`, WSL-native environment path, pinned upstream source,
E00 qualification, Open-Core resume, systems/deployment/report commands, and
software qualification commands in `FINAL_STATUS.md`.

## Appendix F. Failure Taxonomy

`FAILURE_TAXONOMY.md` defines F01-F18 and maps observed failures to evidence.
