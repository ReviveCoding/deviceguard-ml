# Intended Use, Misuse, and Responsible-Use Boundaries

## Intended use

DeviceGuard-ML is an independent research and portfolio system intended for:

- studying fraud-risk model reliability under temporal shift and class imbalance;
- evaluating calibration and constrained review policies;
- studying operational diagnostics, drift, slicing, and failure regimes;
- investigating model portability and edge-oriented trade-offs;
- studying privacy-preserving federated-learning mechanisms under explicitly synthetic partition units;
- evaluating reproducibility, evidence governance, and CI/release-engineering practices.

## Not intended for

- automatic real-world transaction blocking;
- Apple Pay or Apple Wallet production decisions;
- credit eligibility or lending decisions;
- real-dollar loss prediction from `TransactionAmt`;
- real-user privacy guarantees beyond the exact experimental DP assumptions;
- demographic fairness claims;
- physical iPhone or Neural Engine performance claims;
- causal interpretation of anonymized features or SHAP/pred_contribs;
- substituting research review scenarios for a real human fraud-operations workflow.

## Harm model

### False positives
Can create legitimate-user friction and unnecessary review burden.

### False negatives
Can leave labeled fraud undetected under the experimental definition.

### Calibration failure
Can make a fixed score threshold correspond to a different risk/review burden than intended.

### Temporal/data drift
Can move capture, friction, calibration, and score distributions even when model parameters are unchanged.

### Privacy failure
Can expose more information than the explicitly modeled DP/SecAgg mechanisms protect.

### Evidence/governance failure
Can create unsupported claims through leakage, stale artifacts, post-hoc tuning, or narrative/report inconsistencies.

## Human oversight boundary

`ALLOW`, `REVIEW`, and `HIGH_RISK_ACTION` are generic research scenarios. No report section should imply that the model autonomously executes production decisions or that the scenario represents an Apple operating policy.

## Fairness boundary

The evidence used here does not provide validated demographic attributes required for a responsible demographic fairness analysis. The final report must state that demographic fairness was not established or evaluated, rather than inventing proxy groups.

## Transparency rule

Every high-level conclusion in the final report must indicate whether it is canonical, post-hoc, operational/scenario, external validation, or systems/runtime evidence. Known limitations and negative results must remain visible.
