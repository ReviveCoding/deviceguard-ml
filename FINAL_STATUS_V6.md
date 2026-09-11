# DeviceGuard-ML V6 Final Status

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

Status: `CANONICAL_VALIDATED_READY_TO_COMMIT`.

The frozen `compact_mlp_distilled` produced AP 0.1661, ROC-AUC 0.7592, Brier 0.0756, ECE 0.1429, fraud capture 0.0836, and legitimate friction 0.0071.

At the frozen 0.005 novelty-only budget, Isolation Forest recovered 21 labeled fraud transactions from 2028 supervised false negatives, with 274 additional legitimate reviews (71.19 recovered per 1,000 incremental reviews).

Core ML static artifacts: 9. Core ML runtime and all physical Apple measurements remain blocked. Formal DP epsilon is not reported. SecAgg+ is `BLOCKED_SOFTWARE_DEPENDENCY`.

Quality gates: scientific/engineering/leakage/claim reviews PASS; V5 and V5-posthoc verifiers PASS; ruff format/check PASS; strict mypy PASS; 76 pytest tests PASS; build PASS; fresh wheel import PASS; fresh model deserialization PASS; Core ML static verifier PASS.
