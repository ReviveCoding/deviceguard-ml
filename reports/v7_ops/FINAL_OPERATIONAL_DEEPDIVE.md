# DeviceGuard-ML V7 operational decisioning and monitoring deep-dive

Status: `DESCRIPTIVE_POSTHOC` / `EXPLORATORY_POSTHOC` / `OPERATIONAL_WHAT_IF` over
the sealed `v7-wallet-privacy-deployment-diagnostics-validated` result. No model was
trained, recalibrated, rescored for canonical use, or newly selected. No ensemble was
evaluated.

## Executive operational readout

The 59,054-row locked role contains 2,213 labeled fraud observations (3.747%). At a
matched 1% row-review budget (590 rows), V5 CatBoost, V6 compact raw, V7 calibrated
compact, and V7 portable XGBoost captured 213, 185, 181, and 221 frauds, respectively.
Their descriptive precisions were 36.10%, 31.36%, 30.68%, and 37.46%. This is a
capacity comparison, not a new model-selection result.

At the top 0.1%, descriptive fraud capture ranged from 1.17% to 1.49% and precision
from 44.07% to 55.93%. At 1%, count capture ranged from 8.18% to 9.99%. The
TransactionAmt-weighted fraud capture ranged from 5.92% to 6.82%; TransactionAmt is
an anonymized amount field and is not called currency or loss.

## Lift, gains, and review capacity

All four models concentrate fraud above the 3.747% population prevalence. The full
decile and ventile bands, cumulative fraud gain, TransactionAmt-weighted fraud gain,
and lift curves are in `risk_bands.parquet`. Exact queues from 0.1% through 5% are in
`review_capacity_frontier.parquet`.

The 1% frontier is:

| Model | Queue | Fraud captured | Capture | Legitimate friction | Precision | Fraud / 1,000 reviews |
|---|---:|---:|---:|---:|---:|---:|
| V5 CatBoost | 590 | 213 | 9.62% | 0.663% | 36.10% | 361.0 |
| V6 compact raw | 590 | 185 | 8.36% | 0.713% | 31.36% | 313.6 |
| V7 calibrated compact | 590 | 181 | 8.18% | 0.720% | 30.68% | 306.8 |
| V7 portable XGBoost | 590 | 221 | 9.99% | 0.649% | 37.46% | 374.6 |

`ALLOW / REVIEW / HIGH_RISK_ACTION` is a generic scenario only. In particular,
`HIGH_RISK_ACTION` is not an Apple block policy.

## Frozen-threshold stability

Applying each threshold unchanged across eight contiguous windows produced material
operating variation. V5 capture ranged 8.87%–18.52%, V6 4.10%–11.99%, calibrated
compact 5.18%–13.33%, and portable XGBoost 6.80%–13.24%. Legitimate friction ranged
0.74%–1.44%, 0.44%–1.02%, 0.46%–1.35%, and 0.42%–0.89%, respectively.

The largest absolute diagnostic same-friction threshold displacements were 0.0303,
0.0287, 0.0439, and 0.0331. These label-informed thresholds are explicitly
`DO_NOT_USE_FOR_RETUNING`; they diagnose displacement and are not recommended
operating points.

## FP/FN regimes

Missing-heavy rows dominate the flagged error cohorts: 497/590 V5 FPs, 350/405 V6
FPs, 417/409 calibrated-compact FPs, and 298/369 portable-XGBoost FPs; the cohort
definitions overlap. Missing-heavy misses numbered 703, 792, 766, and 779.
Late-period misses numbered 544, 574, 570, and 561. High-TransactionAmt misses
numbered 292–303. Matched-policy model disagreement exposed 82 V5, 197 V6, 170
calibrated-compact, and 171 portable-XGBoost misses selected by another model.

No semantics are assigned to anonymized features. The case-level table contains only
transaction ID, time, score, TransactionAmt, and missing count.

## Drift, mix shift, and attribution

TransactionAmt had the largest normalized early/late Wasserstein shift (0.462) but
PSI was 0.028. `dist1` missingness changed by 6.34 percentage points and received an
internal `INVESTIGATE` alert; `dist2` changed by 2.69 points (`WATCH`). No unseen
locked categories were observed for the five encoded categorical edge features.

Early-to-late AP changes were -0.0468 (V5), -0.0443 (V6), -0.0209 (calibrated
compact), and -0.0658 (portable XGBoost). Reference-composition reweighting assigned
-0.0307, -0.0290, -0.0303, and -0.0212 to the composition component; the residual
within-slice components were -0.0162, -0.0153, +0.0094, and -0.0446. These are
associational standardizations, not causal decompositions.

Native XGBoost `pred_contribs` exactly replayed the sealed raw predictions (maximum
absolute difference 0; margin additivity error 3.34e-6) with the recorded 235-tree
inference range. Global mean-absolute contribution was largest for `R_emaildomain`
(0.453), `TransactionAmt` (0.372), `card6` (0.252), and `card1` (0.218). The largest
early/late attribution change was `ProductCD` (-0.0355). Contributions are not causal.

## Calibration robustness

V6 raw scores are intentionally uncalibrated and are the clear calibration weak
regime: primary-slice ECE reached 0.356 for `ProductCD=C`, 0.352 in missing-address
rows, and 0.341 in the missingness p90 tail. Calibrated models were much closer
overall, but supported tail/category slices still require reliability-table review;
point estimates, score-tail calibration, and 1,000-replicate contiguous-block Brier/ECE
intervals are in `calibration_slices.parquet` and `reliability_tables.parquet`. Slices below
500 rows or 15 frauds are suppressed; exploratory slices are not ranked.

## Champion/challenger complementarity

At 1%, V5 and portable XGBoost had rank correlation 0.833 and selected-set Jaccard
0.542, with 162 common TPs, 51 V5-only TPs, and 59 XGBoost-only TPs. Portable
XGBoost supplied 22.9 incremental frauds per 1,000 changed decisions relative to V5,
but its paired 95% fraud-capture-difference interval was [-0.0137, 0.0204]. The V6
and calibrated-compact rankings were nearly identical (Spearman 0.995; Jaccard 0.772)
but their probability calibration differed sharply. This is complementarity evidence,
not superiority evidence, and no ensemble was tested.

## Normalized cost-ratio scenarios

With FP cost fixed to 1, increasing the FN ratio from 1 to 100 shifts the lowest-cost
point on the coarse diagnostic grid from essentially no review toward progressively
larger queues. For example, the lowest grid point was 0–0.05% review at ratio 1,
5% at ratio 5, 5%–10% at ratio 10, 20% at ratio 25, 50% at ratio 50, and 100% at
ratio 100. This is `SCENARIO_ONLY_NOT_REAL_DOLLARS`; grid minima are not production
threshold recommendations.

## External public-method validation

The sealed OpenML 42175 evaluation has 42,722 rows and 52 fraud observations. At a
0.1% queue, logistic, compact neural, and XGBoost captured 36, 34, and 37 frauds
(69.23%, 65.38%, 71.15%) with precision 85.71%, 80.95%, and 88.10%. At 1%, capture
was 80.77%, 80.77%, and 78.85%. Temporal subwindows contain too few frauds for the
frozen exploratory support rule and are suppressed. These results are
`EXTERNAL_PUBLIC_METHOD_VALIDATION_POSTHOC`, not direct transfer or a new holdout.

## Federated/privacy operations

Across the sealed five-round Flower runs, baseline AP was about 0.099. Non-IID client
AP dispersion exceeded IID by 0.0232 in the baseline, while worst-client AP was
0.0368 lower. At matched noise multiplier 2 and identical epsilon 5.3777, DP+SecAgg
minus DP AP was -0.0159 (IID) and -0.00775 (non-IID); wall-clock ratios were 1.255
and 1.178. Noise/epsilon/utility rows are descriptive sealed-ledger replays. SecAgg
does not supply epsilon, and complete SecAgg wire-byte overhead remains unavailable.

## Monitoring design

Eight contiguous monitoring windows produce row-count, prevalence, missingness,
unseen-category, quantile-shift, score distribution, risk-band, quality, capture,
friction, and precision tables. Alerts use `INFO / WATCH / INVESTIGATE / ESCALATE`.
The 118 emitted checks contain 105 INFO, 10 WATCH, and 3 INVESTIGATE states; none is
an automatic decision. Thresholds are internal diagnostics, not Apple or industry
standards.

Label lags of 1, 3, 7, 14, and 30 days are `SCENARIO_ONLY_LABEL_DELAY`. Input drift,
missingness, score drift, and review rate remain observable before maturity; AP,
calibration, capture, precision, and FP/FN metrics require matured labels. No empirical
label-delay behavior is claimed.

## Exact claim boundary

Allowed classes are `DESCRIPTIVE_POSTHOC`, `EXPLORATORY_POSTHOC`,
`OPERATIONAL_WHAT_IF`, `SCENARIO_ONLY_NOT_REAL_DOLLARS`,
`SCENARIO_ONLY_LABEL_DELAY`, `EXTERNAL_PUBLIC_METHOD_VALIDATION_POSTHOC`, and
`FUTURE_HYPOTHESIS`.

This work makes no causal improvement, new canonical superiority, production threshold,
Apple production policy, real-dollar loss, real label-delay, new holdout, ensemble
superiority, or Apple runtime-validation claim.
