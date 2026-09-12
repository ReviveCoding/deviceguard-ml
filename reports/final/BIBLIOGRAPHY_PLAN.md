# Bibliography Plan for the Final Technical Report

The final bibliography should combine primary research papers with official technical documentation. This file is a planning inventory, not yet the formatted reference list.

## Responsible ML / reporting / reproducibility

- NeurIPS Paper Checklist guidelines. Use for claims, limitations, reproducibility, experimental-detail and ethics/checklist framing.
- NIST AI Risk Management Framework 1.0. Use for trustworthy-system framing, especially valid/reliable, safe, secure/resilient, accountable/transparent, privacy-enhanced characteristics.
- Gebru et al., **Datasheets for Datasets**. Use to motivate structured dataset documentation.
- Mitchell et al., **Model Cards for Model Reporting**. Use to motivate intended-use, evaluation, limitation and model-context documentation.

## Production ML systems

- Breck et al., **The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction**. Use in the testing/monitoring and CI/release-engineering discussion.
- Sculley et al., **Hidden Technical Debt in Machine Learning Systems**. Use to position non-model system risks, data/configuration dependencies, feedback, monitoring and maintenance.

## Fraud / imbalance / temporal reliability

Add primary literature on:
- fraud detection under severe class imbalance;
- precision-recall evaluation for imbalanced classification;
- temporal drift/concept drift in fraud/risk systems;
- delayed labels and fraud feedback loops;
- calibration in binary classification.

Selection rule: prefer peer-reviewed or foundational references; distinguish domain literature from project-specific empirical findings.

## Tabular ML and foundation models

Add primary papers for:
- XGBoost;
- CatBoost;
- FT-Transformer / deep tabular baselines;
- TabM;
- TabR;
- TabPFN / TabPFN-3 documentation/paper where licensing permits citation.

Use these only to explain model families and inductive biases, not to imply DeviceGuard reproduces all published benchmark claims.

## Calibration and decisioning

Add foundational references for:
- Platt scaling;
- isotonic regression calibration;
- beta calibration;
- Brier score / reliability diagrams;
- expected calibration error caveats;
- selective prediction / constrained decision policies where relevant.

## Privacy-preserving federated learning

Add primary literature for:
- FedAvg;
- differential privacy;
- Rényi Differential Privacy;
- privacy accounting / sampled Gaussian mechanisms as appropriate;
- Bonawitz et al. practical secure aggregation;
- Flower framework official documentation for exact implementation details used in DeviceGuard.

Official implementation references:
- Flower `RdpAccountant` API
- Flower Secure Aggregation protocol documentation
- Flower SecAgg+ example (`SecAggPlusWorkflow` + `secaggplus_mod`)

## Core ML / deployment

Use Apple Core ML Tools official documentation for implementation facts:
- source-to-Core-ML conversion;
- `MLModel.predict()` runtime verification;
- macOS requirement for Python prediction API;
- compute-unit semantics;
- target-platform verification caveat;
- compression/optimization APIs where reported.

Do not use documentation citations to imply physical iPhone validation that was not performed.

## External datasets

- IEEE-CIS Fraud Detection source/competition documentation as licensing/access allows.
- OpenML dataset 42175 metadata and original Worldline/ULB credit-card fraud paper/source.

The final report should distinguish dataset-source citations from DeviceGuard's own derived results.

## Citation style

Recommended: numbered IEEE-style references for the technical report, with URLs/access dates for framework/tool documentation and standard bibliographic entries/DOIs for papers.

## Citation-quality rules

1. Prefer original papers over secondary summaries.
2. Prefer official framework/vendor documentation for exact API/runtime behavior.
3. Do not cite a project artifact as external proof of a general ML claim.
4. Do not use a vendor document to support an empirical DeviceGuard result; DeviceGuard artifacts remain the source of its measured numbers.
5. Every claim in Related Work should be distinguishable from DeviceGuard's own experimental evidence.
