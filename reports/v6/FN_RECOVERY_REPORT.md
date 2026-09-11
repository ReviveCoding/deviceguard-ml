# False-Negative Recovery Report

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

At the frozen 0.005 novelty-only budget, Isolation Forest recovered 21 labeled fraud transactions from 2028 supervised false negatives, with 274 additional legitimate reviews (71.19 recovered per 1,000 incremental reviews).

Channel B operated only on rows not already selected by Channel A, so overlap is exactly zero by construction. `TransactionAmt` totals are descriptive magnitudes, not currency or loss.
