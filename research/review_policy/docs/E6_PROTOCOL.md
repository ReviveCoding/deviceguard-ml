# DeviceGuard E6 historical review exchange

This experiment asks how many additional labeled frauds a local residual model selects when each evaluation day's review count is fixed. The operational reference is the E4 shared 14-field histogram gradient booster with policy C. Policy C makes decisions on arrival, uses a probability floor of 1/6 and reallocates the remaining daily capacity hourly. E6 evaluates a queue reviewed at the close of a day. Evaluation labels are used after the exchange decisions to count the frauds captured.

## Cohorts and information timing

Use the frozen E3 14-field model, encoder and calibration. The fitted model and its calibrator end with VALIDATION on IEEE day 101. Generate scores for subsequent chronological data using the existing C kernel. Obtain policy C flags once with the published chronological replay. In each window and day, let K equal the number of actual C flags in that segment. At a partial first or last day, the segment uses only its own transactions and review count. Development and final include disjoint segments of day 161. The pooled uncertainty calculation combines the two segments on that calendar day.

For fitting the residual, use the published older_cal start on day 109 and all eligible complete days through day 133 inclusive. Seven complete calendar days separate the last usable label day from the start of development on day 141. This delay is a scenario assumption. The archive contains transaction times and labels. Sort each training day's rows by the frozen shared margin, breaking ties with the lower transaction ID. Within the boundary band, pair the closest insider and outsider, then the second closest on each side, and so on. The past base-model predictions used for these pairs are chronologically out of sample. Fit one residual and freeze it across both evaluation windows.

| Window | Zero-based rows, stop exclusive | Live C reviews | Live C frauds | Frauds in daily shared-score comparator |
|---|---|---:|---:|---:|
| Development | [472432, 531486) | 1546 | 446 | 441 |
| Final historical | [531486, 590540) | 1646 | 525 | 521 |

Earlier work already examined these periods. Any gain here is historical evidence. The later official IEEE transactions have no linked fraud outcome, and the project has no follow-up investigation or recovery records.

## Fitted correction and decision

1. Start the day-end comparator with the K highest shared scores. Keep at most floor(K/5) positions on each side of its cutoff for possible exchange. Shorten the band when too few unselected transactions exist.
2. Use the same 14 current-transaction fields at inference. Apply log1p and historical standardization to amount, dist1 and dist2. Treat the other 11 encoded identity and category fields as nominal, with one-hot encoding and an all-zero block for unknown categories. Fit preprocessing on the historical boundary rows. Use a logistic pairwise loss only on pairs with different historical labels. The fixed shared log-odds difference is the offset. Fit additive residual coefficients by minimizing mean logistic loss plus 0.02 times half the squared coefficient norm. Optimize with L-BFGS-B, at most 300 iterations. Zero informative pairs give a zero correction.
3. Score the boundary using shared margin plus residual. Pair the strongest outsider with the weakest insider, continuing in order for at most floor(K/20) pairs. Exchange only when the outsider's corrected score is strictly greater. Ties across the boundary keep the incumbent. Equal scores within either list favor retention or selection of the lower transaction ID. K below 20 permits zero swaps.
4. Score each day's decisions after selection. Report reviews, swaps, added and displaced frauds, shared and corrected capture, and the separate live C result. The primary difference is added frauds minus displaced frauds relative to the daily shared ranking. Report it as a count and per 1,000 arriving transactions. Compute a percentile 95% interval by a paired circular bootstrap of three consecutive calendar days, 4,000 draws with seed 731.

The predefined historical signal requires positive net capture in both windows and a positive lower endpoint for the pooled interval. The result file records the decision and the underlying estimates for either outcome. The 20% candidate band, seven-day maturity, L2 coefficient and signal criterion are fixed design choices for this first run. The candidate uses local fields only. Server scoring and changes to live probability calibration are separate follow-up questions.

## Outputs

Each explicit run writes a new directory under `results/e6`. The directory contains `result.json`, `daily.csv`, `exchanges.csv`, `residual.joblib` and `provenance.json`. The exchange ledger contains the selected and displaced transaction IDs, labels and scores. A synthetic check exercises ties, zero and small budgets, the 5% cap and held-out label independence. The real-data launcher separately rechecks the original input digests, baseline receipts and regression tests.

The launcher also verifies the frozen E1 all-request FPR and delayed-response case, and a synthetic as-of ledger spanning midnight. The registered attempt links to the readiness evidence. The E6 writer saves a private `decisions.npz` with one row per evaluation arrival, its ID, timestamp, eventual label, calendar cap, and the selections of live C, daily shared ranking and the residual candidate. The scalar `final_start` marks the first final row and `opening_live` counts slots already used before the development segment on its first day. Day-end rankings use the historical segment's arrival date for accounting. Actual feedback times are unavailable.

All three selections must reconcile with the same transaction-level counter and daily budget, including the two fragments of day 161. The operational comparison reports whether the candidate strictly exceeds live C in both windows. It is additional to the prespecified historical signal.
