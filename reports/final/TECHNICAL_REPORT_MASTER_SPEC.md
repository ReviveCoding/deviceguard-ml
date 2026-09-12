# DeviceGuard-ML Final Technical Report Master Specification

## Working title

**DeviceGuard-ML: Reliability-First Fraud Risk Modeling Under Temporal Shift, Edge Constraints, Privacy, and Operational Review Budgets**

**Subtitle:** A governed experimental framework for calibration, deployment portability, privacy-preserving learning, monitoring, and reproducible ML systems.

## Central thesis

> **Fraud-model reliability is a system property, not a leaderboard property.**

DeviceGuard-ML studies fraud-risk ML as a full decision system. Model ranking alone is insufficient: calibration, review policy, temporal shift, resource constraints, novelty, privacy mechanisms, monitoring, and evidence integrity can each materially alter whether a model remains useful and trustworthy.

## Report cutoff and authority

All final-report claims are bound to `v7-wallet-ci-validated`, which resolves to commit `c0e81923ee5a86fa6313eb4a60ccd0c00cb847c2`.

Historical narrative reports remain lineage records. When a historical narrative conflicts with a later validated state, the final report uses the latest canonical JSON/Parquet/evidence artifact at or before the cutoff.

The report itself must not retrain models, recalibrate, regenerate predictions, alter historical tags, or conduct new model selection.

## Primary research questions

### RQ1 — Predictive reliability
Under temporal shift and constrained transaction-time information, how reliably do different model families rank fraud risk?

Scope: traditional trees, logistic regression, neural tabular models, TabPFN/TabR baselines, teacher/student distillation, FULL/EDGE/MIN contracts.

### RQ2 — Decision reliability
How do calibration and frozen review/friction budgets transform predictive scores into stable operational decisions?

Scope: Platt, beta, isotonic, Brier, ECE, slope/intercept, fraud capture, legitimate friction, review precision, frozen-policy threshold stability.

### RQ3 — Operational robustness
How does a frozen fraud-risk system behave under temporal shift, missingness, data-quality variation, novelty, changing review capacity, and model disagreement?

Scope: temporal slicing, drift, FP/FN forensics, novelty-only recovery, attribution drift, champion/challenger complementarity, review-capacity and normalized-cost scenarios.

### RQ4 — Deployment and governance
What trade-offs emerge when edge portability, privacy-preserving learning, secure aggregation, external validation, reproducibility, and CI constraints are added?

Scope: compact models, Core ML, compression, federated learning, RDP accounting, SecAgg+, external public method validation, evidence governance, CI/runtime parity.

## Secondary questions

1. When does calibration improve probability reliability while degrading ranking because of ties?
2. Does novelty detection recover supervised false negatives efficiently enough to justify incremental review burden?
3. How stable are fixed policy thresholds across time windows?
4. How much of metric change is associated with population composition versus within-slice behavior?
5. Does model ordering persist across datasets?
6. How do IID/non-IID federated partitions and privacy noise affect utility dispersion?
7. What does Core ML portability preserve, and what remains unvalidated without physical-device testing?
8. Which monitoring signals remain observable before labels mature?

## Evidence classes

Use visible labels on every figure/table:

- `[C]` CANONICAL
- `[P]` DESCRIPTIVE/EXPLORATORY POST-HOC
- `[O]` OPERATIONAL WHAT-IF / SCENARIO
- `[E]` EXTERNAL PUBLIC METHOD VALIDATION
- `[S]` SYSTEMS / RUNTIME / CI

Never combine evidence classes without an explicit comparison caveat.

## Main contributions

1. **Governed temporal fraud evaluation.** Chronological roles, explicit FIT/VALIDATION/CALIBRATION/POLICY/CANDIDATE_SELECTION/LOCKED roles, frozen protocols, hash-bound evidence, and paired temporal resampling.
2. **Calibration and friction-aware decisioning.** Model-specific calibrators and frozen review/friction policies, with explicit distinction between discrimination, calibration, and decision quality.
3. **Operational reliability diagnostics.** Review-capacity frontiers, threshold stability, slicing, FP/FN taxonomies, drift, mix-shift standardization, attribution drift, and monitoring runbooks.
4. **Deployment and privacy closure.** Compact/portable model candidates, Core ML conversion/runtime parity, federated simulation, formal RDP accounting, SecAgg+, and privacy/utility systems analysis.
5. **Evidence governance and release engineering.** Fail-closed recovery, immutable lineage, verifier repairs without scientific changes, cross-platform hosted CI, ephemeral self-hosted full-evidence gating, and claim-boundary enforcement.

## Report structure

### Part I — Problem and Research Design
1. Introduction
2. Related Work and Positioning
3. System, Threat, Decision, and Harm Model
4. Data, Feature Contracts, and Evidence Classes
5. Experimental Governance and Statistical Methods

### Part II — Canonical Scientific Evidence
6. Predictive Modeling under Feature Constraints
7. Calibration and Friction-Constrained Decisioning
8. Novelty Detection and Missed-Fraud Recovery

### Part III — Operational Reliability
9. Temporal Stability, Slicing, and Failure Forensics
10. Drift, Attribution, and Monitoring
11. Review Capacity, Threshold Stability, and Decision Sensitivity

### Part IV — Deployment and Privacy
12. Edge Models, Compression, and Core ML
13. Federated Learning, Differential Privacy, and Secure Aggregation
14. External Public Method Validation

### Part V — Engineering Integrity and Synthesis
15. Reproducibility, Evidence Governance, and CI
16. Threats to Validity, Responsible Use, and Claim Boundaries
17. Cross-Evidence Synthesis and Conclusions
18. Future Research Roadmap

## Chapter-level content plan

### 1. Introduction
- Fraud detection as a constrained decision problem, not an isolated classifier.
- Reliability dimensions: ranking, calibration, policy, shift, resources, privacy, monitoring, evidence integrity.
- State the four RQs and five contributions.
- State upfront what is not claimed: Apple production impact, real-dollar loss, real-user DP, physical iPhone/Neural Engine performance, demographic fairness, causal feature importance, prospective untouched holdout.

### 2. Related Work and Positioning
Organize by six themes: imbalanced fraud classification; temporal/distribution shift; calibration/selective decisioning; tabular deep/foundation models; FL/DP/SecAgg; production ML monitoring/reproducibility. Position DeviceGuard as a lifecycle integration and evidence-governance contribution rather than a claim to invent each component.

### 3. System, Threat, Decision, and Harm Model
Show: transaction-time features → risk score → calibration → frozen policy → ALLOW/REVIEW/HIGH_RISK_ACTION scenario → delayed outcome → monitoring → next-version evidence.
Threats: temporal shift, missingness, rare patterns, stale thresholds, resource constraints, privacy leakage, reproducibility failures.
Harms: FP legitimate-user friction; FN missed fraud; poor calibration → unstable policy; privacy failures → leakage; drift → unintended operating-point change.

### 4. Data, Feature Contracts, and Evidence Classes
Separate V1/V2 simulated evidence, IEEE-CIS public external evidence, OpenML 42175 external method validation, post-hoc diagnostics, operational what-if studies, and CI/runtime evidence.
Include a dataset datasheet summary for IEEE-CIS and OpenML 42175.

### 5. Experimental Governance and Statistical Methods
- Program-level evolution is iterative.
- Individual canonical experiments are prespecified and frozen before final readout.
- Explain Freeze A/Freeze B, hashes, locked roles, claim ledgers, immutable tags.
- Define AP/AUC, capture, legitimate friction, review precision, Brier/ECE/slope/intercept, resource metrics, epsilon/delta.
- Explain contiguous temporal block bootstrap and why IID row bootstrap is inappropriate where temporal dependence matters.
- Distinguish primary estimands from diagnostics.

### 6. Predictive Modeling under Feature Constraints
- Summarize V2 model ladder as architecture exploration, not the final external comparison.
- V4: FULL/EDGE/MIN external comparison; FULL XGBoost AP 0.5798 under its protocol.
- V5: fixed 14-feature EDGE controlled comparison; CatBoost point AP 0.191319 vs TabPFN-3 0.180937; paired interval crosses zero → `INCONCLUSIVE_EDGE`.
- Distillation: positive simulated supplement in V2 but controlled V5 result `INCONCLUSIVE_DISTILLATION`; emphasize regime dependence.

### 7. Calibration and Friction-Constrained Decisioning
- Raw vs calibrated compact model.
- Brier 0.075590 → 0.033624; ECE 0.142876 → 0.002476; slope/intercept 0.704/-2.301 → 1.016/0.014.
- AP 0.166082 → 0.152015; isotonic ties can change ranking.
- Core lesson: ranking quality ≠ probability calibration ≠ operational decision quality.

### 8. Novelty Detection and Missed-Fraud Recovery
- Isolation Forest novelty-only queue as a complementary channel.
- Frozen 0.005 budget: 21 labeled fraud recovered from 2,028 supervised FNs, 274 additional legitimate reviews.
- Conclude incremental recovery, not replacement of the supervised model.

### 9. Temporal Stability, Slicing, and Failure Forensics
- Temporal, amount, ProductCD, missingness, address/distance and supported intersection slices.
- FP/FN taxonomy with support rules.
- Explicitly avoid invented semantics for anonymized fields.
- Explain suppressed low-support slices.

### 10. Drift, Attribution, and Monitoring
- Feature and missingness drift, score drift, PSI/Wasserstein.
- Mix-shift standardization: composition-associated vs within-slice residual, with no causal language.
- XGBoost native contributions / SHAP-style attribution drift; attribution is associative, not causal.
- Monitoring taxonomy and repaired metric-specific severity thresholds.

### 11. Review Capacity, Threshold Stability, and Decision Sensitivity
- Review fractions from 0.1% through 5%.
- At matched 1% review budget: V5 CatBoost 213 frauds, V6 compact 185, V7 calibrated compact 181, V7 portable XGBoost 221; descriptive only.
- Frozen threshold window-to-window variation.
- Normalized FP:FN cost scenarios labeled `SCENARIO_ONLY_NOT_REAL_DOLLARS`.
- Label-delay scenarios are hypothetical, not empirical.

### 12. Edge Models, Compression, and Core ML
- Quality-size-portability trade-off between compact MLP and portable XGBoost.
- Core ML-compatible XGBoost source ~4.96 MB, Core ML artifact ~2.72 MB, canonical AP 0.180702, Brier 0.033123, ECE 0.001462.
- Update final state with CI closure: actual GitHub-hosted macOS Apple Silicon `MLModel.predict()` parity over 32 deterministic synthetic cases; max absolute error 6.654285478191468e-08.
- Physical iPhone, Neural Engine, device latency/memory/thermal/power remain unvalidated.

### 13. Federated Learning, Differential Privacy, and Secure Aggregation
- Keep FL, DP, SecAgg conceptually separate.
- Synthetic client partitions, not people/devices.
- Formal RDP accounting only under the exact frozen synthetic-partition assumptions.
- Delta 1e-5; epsilon grid from V7 canonical evidence.
- Actual SecAgg+ execution; secure aggregation supplies no epsilon.
- Joint DP+SecAgg: same epsilon as DP-only under the same Gaussian event ledger; systems overhead reported separately.

### 14. External Public Method Validation
- OpenML 42175 v1 selected from metadata before outcomes.
- Chronological split.
- Within-dataset ranking: Logistic AP 0.712632, compact neural 0.705404, XGBoost 0.694577.
- Do not compare raw AP magnitude directly with IEEE-CIS because class prevalence and feature semantics differ.
- Correct synthesis: model ordering is not universal across datasets.

### 15. Reproducibility, Evidence Governance, and CI
- Fail-closed incident table: power interruption recovery, pyc manifest defect, FP/FN denominator inconsistency, alert-contract repair, Core ML parity mismatch, self-hosted checkout isolation.
- Separate scientific-result changes from metadata/verifier/report repairs.
- Final CI: Ubuntu PASS, Windows PASS, macOS Core ML runtime PASS, private ephemeral Full Evidence PASS, 115 scientific tests, 10 CI contracts, 48 sealed runtime records unchanged.

### 16. Threats to Validity, Responsible Use, and Claim Boundaries
Four subsections: internal validity, statistical conclusion validity, construct validity, external validity. Include intended use/misuse and explicit unsupported claims.

### 17. Cross-Evidence Synthesis and Conclusions
Final synthesis should not be “XGBoost wins.” It should establish:
1. no single model family dominates universally;
2. calibration and policy materially change operational behavior;
3. frozen policies are not temporally stationary;
4. novelty is complementary;
5. deployment is a Pareto problem;
6. FL, DP, and SecAgg solve different problems;
7. reliable ML requires evidence governance and monitoring.

### 18. Future Research Roadmap
Prioritize by evidence-strength gain: truly prospective chronological evaluation; physical iPhone/Neural Engine measurements; real label-maturity/human-review data; shadow champion/challenger deployment; adversarial/adaptive fraud; more realistic FL participation/dropout/poisoning; signed releases/SBOM/attestation.

## Main-text page budget

- Front matter + executive summary: 4–5 pages
- Part I: 10–12
- Part II: 10–12
- Part III: 8–10
- Part IV: 8–10
- Part V: 8–10
- Target main report: **50–55 pages**
- Technical appendices: **30–50 pages**

## Flagship figures

1. DeviceGuard lifecycle and system architecture
2. Evidence lineage / Freeze DAG
3. V5 controlled EDGE comparison with uncertainty
4. Calibration reliability before/after
5. Review-capacity frontier
6. Frozen-threshold temporal stability
7. Quality-size-portability Pareto frontier
8. Privacy-utility-systems frontier

Secondary figures: FP/FN heatmaps; drift/attribution drift; external validation ranking; CI/evidence architecture.

## Core tables

1. Evidence comparability matrix
2. Dataset summary / datasheet table
3. Feature contracts (FULL/EDGE/MIN)
4. Canonical model comparison table
5. Calibration results
6. Review-capacity frontier
7. Temporal stability summary
8. FP/FN taxonomy summary
9. Deployment frontier
10. Formal DP/SecAgg table
11. External method validation table
12. Reproducibility/CI closure table
13. Claim-boundary table

## Appendices

A. Version/evidence timeline and tags
B. Full hyperparameter registry
C. Full metric tables and uncertainty intervals
D. Calibration/reliability tables
E. Bootstrap and statistical definitions
F. Slice definitions and support tables
G. FL/DP accountant assumptions and ledgers
H. Core ML manifests / runtime fixture contract
I. Evidence hashes, commits, and tags
J. CI workflows and release-gate design
K. Dataset datasheets
L. Model cards for three representative models
M. NeurIPS-style reproducibility/limitations checklist mapping

## Writing rules

- Never use a historical status file as final authority when a later validated artifact supersedes it.
- Never compare AP magnitudes across datasets as if prevalence and task semantics were identical.
- Never call TransactionAmt currency or loss.
- Never call synthetic FL partitions users/devices.
- Never equate Secure Aggregation with Differential Privacy.
- Never interpret SHAP/pred_contribs causally.
- Never describe post-hoc slices as confirmatory superiority evidence.
- Never call GitHub macOS runtime validation physical iPhone or Neural Engine validation.
- Clearly distinguish program-level iterative evolution from experiment-level prespecification.

## Final report deliverables

1. Full technical report, 50–55 pages main text plus appendices.
2. 8–12 page portfolio version.
3. 2-page executive brief.
4. 1-page interview technical cheat sheet.
5. Machine-readable report evidence index and claim ledger.
6. Report build manifest bound to the exact source snapshot and final PDF hash.
