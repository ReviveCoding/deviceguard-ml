# Dataset Documentation for the Final Technical Report

This document adapts datasheet-style documentation to the datasets used by DeviceGuard-ML. It is not a claim that DeviceGuard created these datasets.

## DeviceGuard simulated/open-core data

**Purpose in report:** architecture exploration, stress testing, delay scenarios, novelty, ablations, early privacy/deployment experiments.

**Evidence class:** simulated canonical evidence.

**Important limitations:** offline synthetic/semi-synthetic evidence; not external fraud validation; no real-user or real-chargeback claim.

**Report treatment:** summarize generation logic, temporal stream construction, fraud-family controls, feature tiers, label-delay scenarios, and evidence boundaries. Keep detailed generator parameters in appendix.

## IEEE-CIS Fraud Detection

**Purpose in report:** main public external benchmark and controlled EDGE reanalysis.

**Uses across program:** V4 broad external comparison; V5 fixed 14-feature controlled EDGE comparison; V6/V7 deployment/privacy extensions; V5/V7 operational diagnostics.

**Key temporal field:** `TransactionDT`.

**Important evidence boundary:** later V5–V7 roles were historically exposed by earlier work. They are prespecified public-data reanalyses, not virgin prospective holdouts.

**Feature-contract rule:** FULL, EDGE, and MIN contracts are not directly interchangeable. The final report must not treat V4 FULL vs V5 EDGE AP differences as causal feature-ablation evidence.

**Semantic restrictions:** anonymized features must not be assigned unsupported real-world meanings; `TransactionAmt` is not called currency or loss.

**Licensing/publication boundary:** dataset/model/report redistribution rights remain a publication consideration; the private canonical repository intentionally skipped a public mirror when redistribution ambiguity remained.

## OpenML 42175 v1 — CreditCardFraudDetection

**Purpose in report:** external public method validation, not direct transfer of the IEEE model.

**Origin:** Worldline/ULB European-card research dataset as recorded in V7 evidence.

**Rows:** 284,807 total in source dataset.

**Fraud examples:** 492 total in source dataset; final evaluation block contains 42,722 rows and 52 fraud examples.

**Features:** anonymized PCA-derived features plus dataset-provided time/amount fields; PCA features are never mapped to IEEE_EDGE feature semantics.

**Selection governance:** dataset metadata/eligibility selection was frozen before model outcomes were inspected.

**Validation protocol:** chronological split using `Time`.

**Key limitation:** only 52 fraud observations in the evaluation block; interval estimates are correspondingly broad.

**Cross-dataset interpretation:** use within-dataset ordering, lift, review capacity, and calibration. Do not compare raw AP magnitude against IEEE-CIS as if prevalence/task semantics were identical.

## Dataset reporting checklist for the final report

For every dataset include:

- provenance and source/version;
- role in the research program;
- evidence class;
- row/label counts relevant to the reported split;
- temporal key or lack thereof;
- feature semantics and anonymization limits;
- split methodology;
- historical-exposure status;
- known missingness/imbalance constraints;
- recommended/report-supported uses;
- prohibited interpretations;
- licensing/access/redistribution caveats;
- hash/version binding where available.
