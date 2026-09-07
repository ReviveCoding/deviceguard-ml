# Open-Core / External Synthesis

External evidence is unavailable, so agreement or disagreement between the
simulated Open-Core protocols and IEEE-CIS cannot yet be determined.

The evidence hierarchy remains separated:

- V1 simulated: `BLOCK_DEPLOYMENT`.
- V2 advanced simulated: `RETAIN_XGBOOST`; XGBoost AP `0.1715` and locked fraud
  capture `18.20%` at its model-specific 1% policy threshold.
- V2 same-seed distillation supplement: AP difference `+0.0244`, 95% interval
  `[+0.0147, +0.0307]`; secondary simulated evidence only.
- V3 IEEE-CIS: blocked before data access.
- V3 TabPFN-3: blocked before checkpoint access.
- Apple runtime: blocked; structural Core ML conversion is not runtime evidence.

The best current portfolio model remains XGBoost for the simulated EDGE
lifecycle. This is not a production approval or an external-validity claim.
