# Threats to Validity Framework

## Internal validity

- The overall research program evolved iteratively. Only experiment-level protocols that were explicitly frozen before canonical readout should be described as prespecified.
- IEEE-CIS roles used in later generations were historically exposed by earlier work; later analyses therefore remain prespecified reanalyses of public data rather than untouched prospective tests.
- Calibration, policy-threshold setting, candidate selection, and locked evaluation were separated by role where the protocol required it.
- Historical invalid attempts and stale artifacts remain excluded from current claims.
- Post-hoc slicing and operational diagnostics must not feed back into the already sealed canonical result.

## Statistical conclusion validity

- Fraud labels are highly imbalanced, so AP/PR behavior is central and must be interpreted alongside prevalence.
- Temporal dependence motivates contiguous-block resampling rather than IID row bootstrap for time-sensitive comparisons.
- Many post-hoc slices create multiplicity and low-support risks; unsupported slices are suppressed and exploratory results must not be ranked as if confirmatory.
- External OpenML evaluation contains only 52 fraud observations in the evaluation block, so interval estimates are necessarily broad.
- ECE depends on binning; final calibration claims therefore combine Brier, ECE, slope/intercept, and reliability tables.
- Point ranking does not imply superiority when paired uncertainty crosses zero.

## Construct validity

- `TransactionAmt` is an anonymized amount field; it is not assigned a currency and is not treated as realized fraud loss.
- `SYNTHETIC_CLIENT_PARTITIONS` are deterministic experimental partitions, not people, phones, customers, or Apple devices.
- `HIGH_RISK_ACTION` is a generic scenario label, not an Apple block policy.
- Anomaly/novelty scores do not establish the existence of a new real-world fraud class.
- SHAP/XGBoost contribution values describe model attribution, not causal feature effects.
- Formal DP guarantees apply only to the explicitly frozen neighboring relation, sampling/accounting assumptions, clipping/noise settings, releases, and synthetic-partition unit.
- Secure Aggregation protects update visibility but does not itself provide epsilon.

## External validity

- No production transaction stream was evaluated.
- No Apple proprietary data, Apple internal system, Apple Pay production workflow, or Wallet production outcome was studied.
- GitHub-hosted macOS Apple Silicon Core ML parity is not equivalent to physical iPhone or Neural Engine deployment.
- No physical-device latency, memory, thermal, or power measurements were collected.
- The public IEEE-CIS and OpenML datasets differ materially in prevalence, feature semantics, and evaluation setting; raw AP magnitudes should not be compared cross-dataset as if they were on one scale.
- Demographic fairness was not evaluated because the required valid demographic attributes are not present in the evidence used here.
- Human-review behavior and true fraud-label maturity delays were not observed; review and label-delay analyses are scenarios rather than empirical production studies.

## Reproducibility validity

- Large runtime evidence is external to Git and hash-bound; hosted CI intentionally does not pretend to reproduce GPU/runtime evidence that is unavailable there.
- The private Full Evidence workflow uses the sealed runtime read-only and verifies hashes before/after.
- Historical verifier/report repairs must remain distinguishable from scientific-result changes.
- The final report must bind itself to the `v7-wallet-ci-validated` cutoff and publish its own evidence manifest and rendered-report hash.

## Responsible-use implications

False positives can create legitimate-user friction; false negatives can leave fraud undetected; miscalibration can shift review burden; temporal drift can move operating points; privacy failures can expose information; misuse of research outputs as production policy can create harm. The report should describe these risks and retain explicit intended-use/misuse boundaries.
