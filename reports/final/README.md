# DeviceGuard-ML Final Technical Report Preparation

This directory contains the frozen design and evidence-governance layer for the final DeviceGuard-ML technical report. It does **not** create new scientific evidence.

## Report cutoff

- Tag: `v7-wallet-ci-validated`
- Commit: `c0e81923ee5a86fa6313eb4a60ccd0c00cb847c2`

## Files

- `REPORT_STATUS_SNAPSHOT.json` — final validated project/runtime/CI state used by the report.
- `TECHNICAL_REPORT_MASTER_SPEC.md` — central thesis, four primary RQs, chapter structure, page budget, figures/tables, appendices, and writing rules.
- `REPORT_COMPARABILITY_MATRIX.json` — what evidence may and may not be directly compared.
- `REPORT_CLAIM_LEDGER.json` — allowed/prohibited claims and headline claim-to-source mappings.
- `REPORT_EVIDENCE_INDEX.json` — section-to-artifact source map and narrative-authority hierarchy.
- `SOURCE_RECONCILIATION_AUDIT.md` — identified stale/superseded narrative states and the V7 DP placeholder issue.
- `THREATS_TO_VALIDITY.md` — internal, statistical, construct, external and reproducibility validity threats.
- `FIGURE_TABLE_INVENTORY.md` — flagship/secondary figure and core table plan.
- `DATASET_DOCUMENTATION.md` — datasheet-style summary requirements for simulated, IEEE-CIS and OpenML evidence.
- `MODEL_CARD_PLAN.md` — model-card plan for V5 CatBoost, V7 compact calibrated, and V7 portable XGBoost.
- `RESPONSIBLE_USE_AND_MISUSE.md` — intended use, misuse, harm model, fairness and human-oversight boundaries.
- `FUTURE_RESEARCH_ROADMAP.md` — future work prioritized by evidence-strength gain.
- `BIBLIOGRAPHY_PLAN.md` — related-work and official-documentation citation plan.

## Governing thesis

> **Fraud-model reliability is a system property, not a leaderboard property.**

The final report should demonstrate that ranking, calibration, operating policy, temporal shift, deployment constraints, privacy mechanisms, monitoring, and evidence integrity jointly determine whether a fraud-risk ML system is useful and trustworthy.

## Next implementation step

Build the report from these frozen specifications. Quantitative content should be generated or checked against the authoritative artifacts identified in `REPORT_EVIDENCE_INDEX.json` rather than copied manually from historical narrative files.
