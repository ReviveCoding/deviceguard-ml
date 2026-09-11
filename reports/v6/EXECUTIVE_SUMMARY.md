# DeviceGuard-ML V6 Executive Summary

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

The frozen `compact_mlp_distilled` produced AP 0.1661, ROC-AUC 0.7592, Brier 0.0756, ECE 0.1429, fraud capture 0.0836, and legitimate friction 0.0071.

At the frozen 0.005 novelty-only budget, Isolation Forest recovered 21 labeled fraud transactions from 2028 supervised false negatives, with 274 additional legitimate reviews (71.19 recovered per 1,000 incremental reviews).

The deployment contribution is a compact 10,241-parameter model with static Core ML portability evidence. Distillation was `INCONCLUSIVE_DISTILLATION`; the stronger XGBoost comparison reached AP 0.1806 but its official Core ML conversion failed due to preserved version/format incompatibility. The project makes no prospective or Apple production claim.
