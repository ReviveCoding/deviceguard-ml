# DeviceGuard-ML Master Execution Specification v2.1

This file persists the governing execution specification supplied on
2026-09-07. The full project title is **Privacy-Preserving On-Device
Transaction Fraud Intelligence under Temporal Drift, Adaptive Fraud, Delayed
Labels, and Resource Constraints**. It is an independent public-data and
synthetic-data study for a portfolio aligned with Apple Wallet Intelligence ML
role 200672668-2459. It does not imply Apple employment, proprietary data,
internal architecture, deployed impact, production SLOs, or unmeasured device
performance.

## Research decision

The central question is whether a privacy-minimized, resource-constrained edge
fraud system improves known and emerging-fraud detection under temporal shift
and delayed labels while meeting separate quality, friction, calibration,
robustness, privacy, size, latency, memory, and reliability gates. Valid final
decisions are `PROMOTE_DEVICEGUARD`, `RETAIN_XGBOOST`, `RETAIN_CATBOOST`,
`RETAIN_COMPACT_MLP`, `RETAIN_LOGISTIC`, and `BLOCK_DEPLOYMENT`. Complexity has
no intrinsic value.

## Evidence tracks and data

Open-Core must complete without credentials using the official Fraud Detection
Handbook source/simulator and a documented extension generator. Raw, staged,
and curated data live in the WSL-native runtime; compact manifests and evidence
live in Git. Separate development, qualification, and locked-final seeds are
mandatory. IEEE-CIS and Sparkov are attempted only under valid Kaggle access
and accepted terms. Their absence is `BLOCKED_USER_ACTION`, never a reason to
downgrade a complete Open-Core study. Generated transactions are always called
simulated; imposed label delays are `SEMI_SYNTHETIC_DELAY_SENSITIVITY`.

Every dataset manifest records source, retrieval time, revision, terms,
hashes, size, row count, schema, target/time/entity semantics, and claim
boundaries. The canonical flow is raw to staged Parquet to validated/curated
Parquet to past-only feature state to model matrix to predictions to canonical
Parquet/DuckDB evidence.

## Integrity and evaluation

Where supported, records carry `t_event`, `t_observed`, and
`t_label_available`; label history may include row j for row i only when
`t_label_available(j) < t_event(i)`. Temporal roles replace random headline
splits: FIT, VALIDATION, POLICY, CALIBRATION, EMBARGO/LABEL_DELAY,
CANDIDATE_SELECTION, FROZEN, and LOCKED_FUTURE. Future-row mutation,
future-label, entity-overlap, target, calibration, and protected-final leakage
tests are release gates.

Three feature contracts are required: FULL, plausible decision-time EDGE, and
small MIN. Past-only rolling state uses shift-before-roll semantics and
deterministic transitions. Models include rules, cost-sensitive logistic,
XGBoost CUDA, CatBoost GPU, compact MLP, one useful GRU/TCN comparator,
MiniBatchKMeans, Isolation Forest, autoencoder, and interpretable DeviceGuard
fusion. An offline FULL teacher and EDGE/MIN student are evaluated when useful.
Weak variants are retained as negative results rather than hidden.

Evaluation separates discrimination, emerging-fraud robustness, legitimate
friction, calibration, privacy, systems scale, deployability, and reliability.
It includes imbalance variants; Platt/isotonic/beta or temperature calibration;
ALLOW/STEP_UP/HIGH_RISK_REVIEW frontiers; review capacity; uncertainty routing;
known versus frozen future-only fraud; defensive adaptive stress; 0/1/3/7/14
day delay; and prequential windows with dispersion, worst window, trends, and
dependence-aware confidence intervals. Selection and tuning never inspect the
locked future.

## Privacy, systems, and deployment

Privacy experiments compare FULL/EDGE/MIN. Differential privacy applies only
to contribution-bounded aggregate telemetry with defensible stable synthetic
customer identities, Gaussian noise, epsilon/delta accounting, and independent
verification; it is not added to transaction scores for marketing value.

Polars and DuckDB are scientific references. Spark local[1/2/4] and Ray CPU or
one `num_gpus=1` actor are compared only after feature, score, rank, decision,
and aggregate parity. Same-machine measurements are never called multi-node.
One physical GPU permits one heavy GPU job. CUDA use requires empirical
framework evidence; failed GPU paths remain failures rather than CPU-equivalent
substitutes. Training/inference time, throughput, VRAM, utilization,
temperature, and transfer effects are measured where possible, with seed
reproducibility distinguished from bitwise determinism.

Viable neural candidates may be compared in FP32, FP16, INT8, pruning, and
palettization/joint variants when supported. Core ML conversion and structural
inspection may run on Linux. Core ML prediction, Neural Engine use, iPhone
latency, and Apple-device memory require measured physical macOS/iPhone access;
otherwise runtime/device gates are `BLOCKED_EXTERNAL` and a reproducible Swift
handoff is produced.

## Lifecycle and evidence governance

Monitoring covers label-free drift/action signals and delayed-label quality.
Scheduled, drift-triggered, delayed-performance, and hybrid retraining are
compared offline. Champion and challenger artifacts bind dataset, feature,
source/config, model, calibrator, policy, and optional Core ML hashes. Shadow
replay, promotion, and deterministic rollback are rehearsed without mutating
locked evidence.

The lifecycle is PILOT, DEVELOPMENT, CANDIDATE_SELECTION, FROZEN,
LOCKED_EVALUATION, ANALYSIS, CLOSED. Every run records identifiers, revision,
dataset/feature/source/config fingerprints, environment, device, seed, times,
state, artifacts, and failure. `RUN_STATE.json`, experiment/failure ledgers,
`CLAIM_LEDGER.json`, and `FREEZE_MANIFEST.json` are authoritative. Evidence is
classified as MEASURED, DERIVED, PROJECTED, SIMULATED, SEMI_SYNTHETIC,
EXTERNAL_CONTEXT, BLOCKED, or UNSUPPORTED.

Raw runs cannot directly author headline claims. Validated canonical Parquet
and DuckDB tables feed statistics, figures, claims, README, and the technical
report. Inference respects temporal dependence through paired time-block,
day/entity-cluster, hierarchical, McNemar, or replicate-level methods; Holm is
used for prespecified families and BH-FDR for exploratory slices where needed.

## Required execution and closure

Experiments E00 through E30 follow the explicit DAG in `PLAN.md`. Each resolves
to PASS, FAIL, REVIEW, BLOCKED_USER_ACTION, BLOCKED_EXTERNAL, or
NOT_APPLICABLE. P0 covers governance, temporal integrity, EDA, strong baselines,
GPU XGBoost, anomaly/fusion/calibration/policy, emerging fraud, label delay,
prequential evaluation, privacy tiers, backend parity, locked evaluation,
software quality, and reporting. P1 covers CatBoost, neural models,
distillation, DP telemetry, adaptive stress, compression, monitoring,
lifecycle, rollback, and Core ML export. P2 cannot delay P0.

E30-CORE freezes development-derived margins for noninferiority, novel-fraud
capture, friction, EDGE loss, calibration, robustness, and deployability, then
executes once. E30-EXTERNAL has a separately frozen protocol if authorized.
Release gates G0-G15 remain independent and unweighted. Unavailable hardware
or credentials remain blocked, never PASS.

Closure requires canonical evidence validation, no silent P0 skips, software
qualification, complete reports and technical report, a scientifically
supported final decision, exact reproduction/resume/handoff commands, ATS-safe
measured resume bullets, and explicit prohibited claims. The detailed required
reports, figures, report chapter structure, failure taxonomy F01-F18,
experiment budgets, E00 measurements, and E00-E30/E30-CORE/E30-EXTERNAL matrix
are mandatory acceptance criteria from the supplied v2.1 prompt.
