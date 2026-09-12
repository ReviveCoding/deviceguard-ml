# Final Technical Report Source Reconciliation Audit

## Scope

This audit reconciles historical narrative documents against the final validated report cutoff: `v7-wallet-ci-validated` → commit `c0e81923ee5a86fa6313eb4a60ccd0c00cb847c2`.

The purpose is not to rewrite historical evidence. It is to prevent the final report from treating historically correct but later-superseded narrative statements as current truth.

## Findings

### 1. README contains historical portfolio-state language

`README.md` still describes earlier generation status and historical blockers. It remains useful for architecture/evolution context, but it is not the final authority for V4–V7 scientific outcomes or the final CI/runtime state.

**Report rule:** use canonical V4/V5/V7 artifacts and the final CI closure for current-state claims; cite README only for lineage/architecture where appropriate.

### 2. V7 Core ML report is historically correct but later superseded by CI runtime evidence

`reports/v7/COREML_XGBOOST_REPORT.md` states that numerical Core ML prediction was blocked because macOS was unavailable at canonical V7 time.

Later CI closure executed actual `MLModel.predict()` on GitHub-hosted macOS Apple Silicon over 32 deterministic synthetic cases, with maximum absolute parity error `6.654285478191468e-08`.

**Report rule:** preserve the historical chronology: static conversion first, actual hosted-macOS runtime parity later. Do not describe this as physical iPhone/Neural Engine validation.

### 3. V7 formal DP narrative contains an unresolved placeholder

`reports/v7/FORMAL_DP_REPORT.md` contains literal `{epsilon_text}`.

The canonical/validated values exist elsewhere and are not ambiguous:

- noise 1 → epsilon 12.301691
- noise 2 → epsilon 5.377728
- noise 4 → epsilon 2.451506
- noise 8 → epsilon 1.143151
- delta = 1e-5

**Report rule:** never copy the placeholder narrative. Pull final values from validated V7 canonical evidence and sealed accountant ledgers.

### 4. Cross-generation AP values are not a single leaderboard

Examples include V4 FULL XGBoost AP `0.5798`, V5 controlled EDGE CatBoost AP `0.191319`, V7 portable XGBoost AP `0.180702`, and OpenML Logistic AP `0.712632`.

These correspond to different datasets, feature contracts, objectives, and class prevalences.

**Report rule:** only compare models directly inside the comparability domains defined in `REPORT_COMPARABILITY_MATRIX.json`.

### 5. Calibration narrative must distinguish calibration from ranking

V7 calibration materially improved Brier/ECE and calibration slope/intercept, but isotonic ties changed AP downward.

**Report rule:** use “calibration improvement” or “probability reliability improvement”; never call this a general predictive-performance improvement.

### 6. Operational deep-dive is post-hoc by construction

Review capacity, threshold stability, slicing, FP/FN taxonomies, drift, attribution, normalized cost scenarios, and label-delay scenarios use sealed predictions/readouts and are descriptive/exploratory/what-if analyses.

**Report rule:** these analyses may diagnose operational behavior and motivate future work, but they do not establish new canonical superiority.

### 7. Monitoring repair changed alert enumeration, not canonical model results

The repaired metric-specific alert contract changed the monitoring profile, including surfacing ESCALATE rows that the earlier implementation hid. The model rankings, predictions, calibration artifacts, review-capacity evidence, and canonical scientific decisions were unchanged.

**Report rule:** state that the monitoring profile materially changed after correcting the frozen severity contract, while canonical model/scientific results did not.

### 8. Program evolution and experiment prespecification must not be conflated

The overall DeviceGuard research program evolved iteratively across V1–V7. Individual canonical experiments, however, used explicit role separation and freeze protocols before final readout.

**Report rule:** never imply the full V1→V7 program was completely prespecified from inception.

## Narrative hierarchy for the final report

1. Canonical machine-readable artifact at/before report cutoff
2. Evidence/claim ledger or immutable tag binding
3. Final validated narrative report for the same evidence block
4. Historical narrative report
5. README / portfolio overview

If levels disagree, use the higher-authority source and document the historical difference when relevant.

## Required automatic checks during report generation

- every headline number resolves to one authoritative source path;
- no literal template placeholder such as `{epsilon_text}` appears in the report;
- no historical “BLOCKED” status is presented as current when later validated evidence closed it;
- no cross-dataset/model-contract metric comparison violates the comparability matrix;
- no prohibited phrase in `REPORT_CLAIM_LEDGER.json` appears without an explicit negation/limitation context;
- every figure/table carries an evidence-class label.
