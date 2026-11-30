# G6 DeviceGuard

## Transaction fraud scoring, edge-to-server routing, and capacity-limited review

English reproduction handbook | November 26, 2026

DeviceGuard studies how to spend a limited fraud-review budget on transactions arriving in time order. A transaction can be scored locally, referred to a slower server model, and flagged for investigation. A server request and an investigation are different actions. E1 through E3 study where a score should be computed. E3 through E5 study which transactions should receive the available review slots.

The strongest model result came from changing the local scorer. On 59,054 final historical transactions, a single boosted model using 14 current-transaction fields captured 587 frauds in 1,999 retrospective review slots. The threshold-adjusted logistic model captured 467 in the same number of slots. The gain was 120 frauds, or 6.00 percentage points of review precision. In the separate arrival-time comparison, the boosted model at its preset probability threshold captured 533 frauds in 1,681 reviews. Those are two different decision rules. The best allocation of review slots varied with the time period, the score distribution, and the availability of labels.

| Experiment | Question | Comparison that answers it | Outcome |
|---|---|---|---|
| E1 | Can a single server worker improve a deployed edge decision under deadlines? | Frozen logistic edge model and exported forest, ten request policies, one common arrival trace | The development-selected OvA rule had 185 more units of final decision loss than the device alone. Only 9,804 of 59,054 universal requests returned on time. |
| E2 | Does recreating the inherited feature pipeline change the result? What does compulsory routing cost? | Compare all encoded entries and transaction decisions, then remove the forced fifth request | All 8,267,560 float32 entries agreed. Optional OvA calls fell from 11,811 to 4,841 with one extra unit of classification loss. |
| E3 | Does the gain come from the scorer, historical features, or the location of inference? | Shared versus action-specific boosting, current versus historical inputs, matched calls and matched reviews | The shared current-transaction model produced the clearest gain. Ten history fields reduced final fraud capture at the 590-slot operating point. |
| E4 | Can a review threshold honor a daily cap and improve decisions across periods? | Daily rank threshold, probability floor, hourly allocation, eight labeled evaluations | The floor helped on final IEEE data, hurt in an early period, and selected zero cases on the external dataset. |
| E5 | Do label-aware policy selection, more training data, recent calibration, or a relational feature improve the decision? | Same-information and same-transaction comparisons, frozen-model controls, nested samples, delayed labels, feature swaps | Recent calibration helped in two historical windows. Adaptive policy gains changed sign with the scoring model. The additional relationship feature lost 23 frauds at matched daily budgets. |

The device role was evaluated on a Linux CPU and the server role on a host with one worker. No physical handset was benchmarked. For the runnable workflow see [Reproduce the study](#1-reproduce-the-study). For a reported number or a discrepant output see [Follow a result from source to output](#9-follow-a-result-from-source-to-output).

The reference configuration for a repeat study is the 14-field shared boosted scorer, with the local score available on every arrival. Keep the daily rank rule and its probability-floor and hourly variants as comparators. The evidence supports measuring the threshold and the review budget for each intended setting. The official later IEEE file supports workload measurement. An independent assessment of future precision, recovered money, or investigator productivity requires linked outcome records that were unavailable for this project.

## 1. Reproduce the study

The companion `G6_DeviceGuard_Reproduction_EN.zip` contains this guide, all four entry points, the pinned environments, two original model exports, C inference kernels, feature and model code, reference aggregates, protocols, and historical audit records. Obtain the two original data archives separately. All paths in this guide are relative to the extracted top-level directory unless marked otherwise. The English text covers the design, commands, results, and limitations. The original Korean exhibits are retained as archival evidence.

### Quick integrity and results check

```bash
unzip G6_DeviceGuard_Reproduction_EN.zip
cd G6_DeviceGuard_Reproduction_EN
python3.11 -B reproduce.py verify
python3.11 -B audit_claims.py
```

The first command inside the folder should finish with `PASS: bundle hashes and published E1, E2, E3, E4, E5 evidence.` Both checks work with the Python standard library and the saved evidence. Use the full run below to regenerate the inputs, retrain the study models, and produce new transaction-level decisions.

### Full run from the two original archives

1. Use Linux x86-64 or Ubuntu under WSL2, CPython 3.11 with `venv`, a working C compiler named `cc`, and space for the raw files and two environments. The reference platform used CPython 3.11.16, GCC 11.4.0 and glibc 2.35 on Ubuntu 22.04. Inference uses the exported coefficients and tree nodes on CPU. The CPU environment handles both training and inference for this workflow.

2. Obtain the original IEEE-CIS competition ZIP and the Fraud ecommerce ZIP containing `Fraud_Data.csv`. If your Kaggle account has competition access and its CLI is configured, these are the download commands. Compare the SHA-256 results with §2 before running. The recorded clean replays used the archived inputs with those exact digests. [IEEE-CIS data](https://www.kaggle.com/competitions/ieee-fraud-detection/data) · [Fraud ecommerce data](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce) · [Competition CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md#kaggle-competitions-download) · [Dataset CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md#kaggle-datasets-download)

```bash
mkdir -p "$HOME/Downloads"
kaggle competitions download ieee-fraud-detection -p "$HOME/Downloads"
kaggle datasets download vbinh002/fraud-ecommerce -p "$HOME/Downloads"
IEEE_ZIP="$HOME/Downloads/ieee-fraud-detection.zip"
ECOM_ZIP="$HOME/Downloads/fraud-ecommerce.zip"
sha256sum "$IEEE_ZIP" "$ECOM_ZIP"
```

3. Create two isolated environments outside the extracted directory. The separate V5 environment recreates the original preprocessing dependency. Run the remaining blocks in the same shell so the path variables remain defined.

```bash
ENVROOT="$HOME/g6-environments"
mkdir -p "$ENVROOT"
python3.11 -m venv "$ENVROOT/main"
python3.11 -m venv "$ENVROOT/v5"
"$ENVROOT/main/bin/python" -m pip install -r environment/requirements.txt
"$ENVROOT/v5/bin/python" -m pip install -r environment/legacy-requirements.txt
cc --version
```

4. Start in the extracted project directory and use a new work directory for an independent run. The work directory contains transaction-level outputs. The reference run used approximately 2.5 GiB for generated files, including approximately 1.8 GiB for the E2 intermediate directory. Allow additional space for both environments, archives, and any preserved earlier runs.

```bash
RUN="$HOME/g6-reproduction-run"
"$ENVROOT/main/bin/python" -B reproduce.py run \
  --ieee "$IEEE_ZIP" --ecommerce "$ECOM_ZIP" \
  --legacy-python "$ENVROOT/v5/bin/python" --work "$RUN"
```

5. Look for `PASS E1` through `PASS E5`, then inspect `$RUN/g6-reproduction.json` for the stage checks and timings. The child processes write to `$RUN/logs/`. Run the independent numerical checks with the fresh transaction arrays.

```bash
"$ENVROOT/main/bin/python" -B audit_claims.py --run-root "$RUN"
"$ENVROOT/main/bin/python" -B rebuild_tables.py --help
```

For a shorter run, append `--through e1` or `--through e3`. E1 needs the IEEE archive, E2 also needs the V5 interpreter, and E4 introduces the external archive. An existing isolated NumPy 2 install can be supplied to E2 with `--numpy2-path`. Repeating the full command against the same work directory rechecks per-stage output digests. Missing or changed stage outputs are preserved under `$RUN/previous-outputs/` before recomputation. A fresh output directory forces recomputation. Keep the interpreter in normal mode so the integrity assertions run.

| Component | Reference implementation |
|---|---|
| Main numerical environment | NumPy 1.26.4, pandas 2.2.3, SciPy 1.13.1, scikit-learn 1.5.2, Polars 1.44.1, coremltools 8.3.0, protobuf 7.36.2. The requirements file carries the full package list. |
| Legacy input reconstruction | NumPy 2.2.6 and Polars 1.44.1 in a second environment. The runner sets BLAS, OpenMP and Polars thread counts to one. |
| Replay clock | E1 uses the recorded clock. E3 reuses the recorded server and selector timings, and E4 the recorded selector timing. E3 also measures local model execution on the current host. Section 9 shows how to collect a fresh clock. |
| Acceptance | File digests require byte identity. Counts and categorical fields match exactly. Floating-point aggregate comparisons in the runner use absolute tolerance `1e-10` and relative tolerance `1e-11`. Host measurements are separately identified. |

## 2. Data and chronology

| Input | Rows and target | Use |
|---|---|---|
| IEEE `train_transaction.csv` | 590,540 rows, 394 columns, 20,663 frauds. `isFraud` is binary. `TransactionDT` is elapsed seconds from the dataset reference. | All native training and labeled evaluations |
| IEEE `train_identity.csv` | 144,233 rows, linked by `TransactionID` | Recreate the historical 431-feature preprocessing path in E2 |
| IEEE `test_transaction.csv` | 506,691 rows and 393 columns, with no fraud target. The first transaction follows the last training transaction by 2,592,093 seconds. | Warm up on 20,825 arrivals, then measure workload over 485,866 arrivals and 175 observed dates |
| External `Fraud_Data.csv` | 151,112 transactions. `class` is binary. The held-out period has 30,583 purchases and 1,398 frauds. | Train and calibrate a separate scorer, then test the review rules on another distribution |

The IEEE raw order is part of the experiment. `TransactionID` must increase strictly and `TransactionDT` must be nondecreasing. Compute the integer day as `TransactionDT // 86400`. Transaction ID, time, and target drive joins, chronology, scheduling and scoring of outcomes. The deployed 14-field scorer takes the fields below in this precise order. The official `sample_submission.csv` contains placeholder predictions. The 14-field official workload run uses the transaction file without an identity join.

```text
TransactionAmt, ProductCD, card1, card2, card3, card4, card5,
card6, addr1, addr2, dist1, dist2, P_emaildomain, R_emaildomain
```

For `ProductCD, card4, card6, P_emaildomain, R_emaildomain`, sort distinct nonmissing FIT values and assign integers starting at 1. Map missing and unseen categories to 0. Impute the other nine fields with FIT medians and store all 14 as float32, giving 56 bytes per request. The Polars parser in `assets.py` infers the schema from 20,000 rows and treats the empty string, `nan`, `NaN`, `null` and `NULL` as null. Earlier E4/E5 refits learn their encoders at their own training cutoff. E5 sample-size pairs share one encoder fitted on their common past population. This keeps the encoder fixed while training size changes.

For the original FIT split the numeric medians were `TransactionAmt=67.955`, `card1=9633`, `card2=369`, `card3=150`, `card5=226`, `addr1=299`, `addr2=87`, `dist1=9`, and `dist2=32`. Category codes in ascending order started at one for `ProductCD` (C, H, R, S, W), `card4` (american express, discover, mastercard, visa), and `card6` (charge card, credit, debit, debit or credit). FIT produced 59 payer-domain values and 60 recipient-domain values. Use the two separate dictionaries in `$RUN/data/e1_confirm/feature_rules.json`. For example, `yahoo.com` encodes to 54 as payer and 55 as recipient.

| Role | Zero-based interval, stop excluded | Rows | Frauds | TransactionDT min to max | Main use |
|---|---|---:|---:|---|---|
| FIT | [0, 295270) | 295,270 | 9,894 | 86,400 to 7,306,520 | Parent model training contract, G6 encoder and E3 boosting |
| VALIDATION | [295270, 354324) | 59,054 | 2,094 | 7,306,535 to 8,745,772 | Parent model selection and E3 Platt calibration |
| CALIBRATION | [354324, 413378) | 59,054 | 2,550 | 8,745,798 to 10,437,996 | E1 probability calibration and E3 call-value learning |
| POLICY | [413378, 472432) | 59,054 | 2,061 | 10,438,003 to 12,192,842 | E1 conditional risk fitting and calibration, E3 threshold selection |
| CANDIDATE_SELECTION, also development | [472432, 531486) | 59,054 | 1,851 | 12,192,900 to 13,990,904 | E1 policy selection and E3 review-volume tuning |
| LOCKED_FUTURE_V5, also FINAL | [531486, 590540) | 59,054 | 2,213 | 13,990,941 to 15,811,131 | Final historical comparison, 22 observed dates |

The original split rule uses time above the preceding role's maximum and at or below the current role's maximum. The row ranges above are its exact realization. “Final” refers to this labeled historical slice. The parent project and multiple G6 experiments used it. The 506,691-row competition test file is the distinct, later, unlabeled population.

For the external experiment, sort purchases stably by UTC `purchase_time`. Align the nominal 60%, 70% and 80% boundaries to the start of the corresponding UTC day. End the training, calibration, warm-up, and evaluation slices at cumulative rows 90,289, 105,467, 120,529, and 151,112. Their sizes are 90,289, 15,178, 15,062, and 30,583. Inputs are log purchase value, log elapsed seconds since signup, sine and cosine of the exact UTC time of day and day of week, and training-category one-hot encodings of source and browser. The external model is fitted to this schema. [Dataset description](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce)

| Artifact | Expected SHA-256 |
|---|---|
| Competition ZIP | `4cc646da09d0a9b265983ffed775b1f9ee15af5266586df610e04d6adae0b829` |
| `train_transaction.csv` | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` |
| `test_transaction.csv` | `2a8e51f1d335a86025d2b7f45beb9b78d0ab1edd726ef531d8b71a8a0065c011` |
| External ZIP | `eb00e6c41cd830dbeff3acd77056aa1beb0861fc3f47109c49ccc5704ff749e2` |
| Recreated G6 `edge_matrix.npy` | `111196fe7ec7ce573b85f74e319a5190bb64d7672ad2bbd296130b7c8e3269a4` |
| Historical V5 edge-file digest recorded in the original manifest | `d9f0466444079872cca5cab156c644023d3f729fc314f55c3615d465f2e8ec79` |
| Retrained E3 `scores.npz`, nine arrays | `886d6e9f22018a4107eebda820c4a13026d4521cacceb7eaf1558cdb2e858e39` |
| E3 `history.npy`, ten history columns | `8a9f23b18f6d964365b41dfd44517d07992c322dcdf652604ca238b1e0f785b8` |
| Archived E3 `evidence.json` | `fc0ddec52eb72a689a130ddf4ce86c02cd69075bf20dd11312ce4dc29b8f7965` |

The source manifests, the E1 freeze file, and `SHA256SUMS` give the remaining raw, model, and package fingerprints.

## 3. Outcome definitions

Treat a flagged transaction as a review and a fraud as positive. Write R for reviews, F for all frauds in the window, TP for flagged frauds, FP for flagged legitimate transactions, and FN for missed frauds. Precision is TP/R, recall is TP/F, and false-positive rate is FP divided by the number of legitimate transactions. Precision is undefined at zero reviews. Average precision (AP) uses the entire ranking. The Brier score is the mean squared probability error. E1 ECE10 is the count-weighted absolute difference between mean probability and observed fraud frequency in ten equal-width bins.

The primary classification loss is `FP + 5 × FN = R + 5 × F − 6 × TP`. Within the same population, a policy difference must equal `ΔR − 6 × ΔTP`. For example, E4 final C used 1,646 reviews, found 525 of 2,213 frauds, and incurred 9,561 loss units. Under these specified costs, a flag has expected loss `1 − p` and a pass has expected loss `5p`. The indifference probability is `1/6`. E1 flags at or above that probability. E4/E5 use a strict threshold and enforce available capacity.

E1 to E3 system cost adds `0.01 × server requests + 0.001 × total latency in milliseconds + 0.01 × cold loads` to classification loss. Where E3 maintains history, the scenario can also charge update time on every arrival. E4/E5 primary decision tables report classification loss. All costs are scenario units. No investigation durations, recovery amounts, actual analyst expenses, or case disposition records were available.

Three review experiments answer different questions. A whole-period top K uses all scores in that period. A matched daily K controls the slots on each date while allowing within-date ranking. An arrival-time policy can use only prior state and the present score. The labels “on time” and “deadline” refer to the modeled server response.

## 4. E1 and E2. Model routing and input reconstruction

### E1. Recreate the two routes and fit a request policy

1. Read the V6 `LogisticEdge.mlmodel` coefficients and intercept. The edge score is `sigmoid(xw + b)`. Read the V7 `xgboost_coreml_compat_v7.mlmodel` nodes and evaluate the 275 exported boosting rounds with the bundled C kernel. Both model exports are frozen. The development-selected iteration was 235. Also score the 235-round prefix as a diagnostic. Fit separate clipped isotonic mappings to each of the three scores on CALIBRATION. Threshold the calibrated probabilities at `p >= 1/6`.

2. Use the first 29,527 POLICY rows to learn the conditional probabilities of edge FP, edge FN, server FP, and server FN. Cross twelve quantile bins of the raw edge score, amount cutoffs at its 33rd and 67th percentiles, and the binary edge action. In each cell, estimate each probability as `(event count + 35 × global event rate) / (cell size + 35)`. On the other 29,527 POLICY rows, isotonic-calibrate total error separately by route, then preserve the estimated FP/FN ratio inside each route. OvA (one-versus-all) uses the edge error probability minus the server error probability. The gain selector uses the difference in expected FP + 5 FN. These selectors can see only information available before a request.

3. Use the development period to select candidate cutoffs and the policy. Score-based policies consider development score quantiles 0.50, 0.65, 0.75, 0.85, 0.90 and 0.95. The recorded candidate list has 40 entries across policy families. The development objective is scenario cost. Within a family choose lower cost, then lower cutoff. For tied ordinary families prefer their stored order. The state-aware challenger must strictly beat the best ordinary family. `freeze.json` records the chosen configuration before the final comparison.

4. Start a single CPU server worker. The reference TCP loopback sends 56 input bytes and returns 8 bytes. Reference times in milliseconds are edge 0.045630, server service 0.127158, transport 0.147127, cold load 2.118400, response deadline 3.579043, and idle timeout 32.552448. Compress the historical interarrival clock using the stored divisor 359166.8606329865 for offered load 1.5 under all-request traffic. Deterministic draws keyed to the transaction inject 2% response loss, using the protocol seed 20261124. Queued work can expire before starting. Started work consumes server capacity even when the response is late. On a lost or late response, return the saved local action.

5. Divide each evaluation slice into consecutive nonoverlapping blocks of five transactions. The budgeted rules permit one call per block. The fixed-position rule uses the third arrival. The random rule picks a reproducible position. The compulsory score rules call on the fifth arrival when none of the first four crosses the cutoff. A partial final block can give different policies one fewer request. The state-aware rule also considers backlog, cold loading, expected success, and latency.

| E1 final rule | Requests | On time | FP | FN | Decision loss | Scenario cost |
|---|---:|---:|---:|---:|---:|---:|
| Device only | 0 | 0 | 2,425 | 1,620 | 10,525 | 10,527.69 |
| Request on every arrival | 59,054 | 9,804 | 2,068 | 1,719 | 10,663 | 11,449.02 |
| Fixed position | 11,811 | 11,556 | 1,997 | 1,723 | 10,612 | 10,737.15 |
| Random position | 11,811 | 11,573 | 2,018 | 1,732 | 10,678 | 10,803.19 |
| Distance to the local decision threshold | 11,810 | 11,574 | 555 | 2,029 | 10,700 | 10,825.15 |
| Estimated local error | 11,810 | 11,574 | 555 | 2,029 | 10,700 | 10,827.20 |
| OvA, selected on development | 11,811 | 11,582 | 755 | 1,991 | 10,710 | 10,837.22 |
| Raw expected cost gain | 11,810 | 11,565 | 1,161 | 1,908 | 10,701 | 10,826.84 |
| Calibrated expected cost gain | 11,810 | 11,592 | 1,156 | 1,901 | 10,661 | 10,788.16 |
| State-aware gain | 11,810 | 11,581 | 1,042 | 1,928 | 10,682 | 10,809.16 |

All ten rules returned an action for all 59,054 arrivals. Development favored OvA at 9,251.20 cost units versus 9,333.69 for device only. On final data, OvA removed 1,670 false alerts but missed 371 more frauds. Unweighted errors fell by 1,299 while weighted classification loss rose 185. The paired loss difference per 1,000 arrivals was +3.13, with a 95% interval of [−4.25, +11.06]. Under universal referral, 49,250 arrivals fell back to the local decision. These consisted of 27,758 jobs that expired in queue, 20,866 late responses, and 626 lost responses. OvA fell back 229 times, all from lost responses. The reference executable files were 1,419 bytes for the edge asset and 2,724,806 for the server asset. On 384 development measurements, median local processing took 0.046 ms, median server round-trip took 0.282 ms, and complete successful routes took 0.349 ms at the median and 1.414 ms at the 95th percentile. Loading and exercising the forest in a separate WSL process added 2,324 KiB of resident memory.

E1 calibrated two distinct quantities. The raw logistic fraud score on final data had Brier 0.310693 and ECE10 0.513786. Isotonic calibration on CALIBRATION reduced them to 0.034355 and 0.003001. For OvA, the probability of an eventual decision error across all final arrivals averaged 0.047835 against an observed 0.046500, with Brier 0.035896 and ECE10 0.002013. These last figures evaluate the router's error forecast, whose target differs from the fraud label.

The 275-round evaluator matched the 32 saved export fixtures with maximum absolute error below `6.66e-8`. The 235- and 275-round raw scores differed on final data by 0.01672 on average, 0.04419 at the 95th percentile, and 0.10298 at maximum. Holding the calibration map fixed, changing the forest length flipped 35 decision labels. Changing the calibration alone on the export flipped 140. Moving from the prefix with its map to the export with its own map flipped 163. The sets of flipped decisions overlap. The shorter prefix is recoverable from the export. The original 235-round runtime was unavailable for a transaction-by-transaction comparison. See `research/g6_routing/{freeze,results,verification,memory}.json` under `source/deviceguard/` for every route, error count, interval, timing, and fixture check.

### E2. Rebuild the inherited feature pipeline and remove compulsory calls

Run the original V4 transaction/identity CSV-to-Parquet code and V5 full 431-column and restricted 14-column feature functions. The raw archive, CSVs, IDs, timestamps, and labels matched reference fingerprints. The two staging worker configurations (4 and 32) produced equivalent input values. The reconstructed 590,540 × 14 array was bit-identical to the G6 edge matrix at all 8,267,560 entries. The preserved historical V5 edge-file digest in §2 differs, and its original file was unavailable. Matching the values of two available reconstructions establishes the G6 input contract. It cannot resolve the byte-level discrepancy in the missing historical file. The E2 replay matched all 83 arrays it checked in the E1 ledger and the final decisions and losses of all ten policies. Earlier E1 repeatability checks covered a common subset of 73 arrays.

In the optional-call arm, apply the same cutoff to the fifth arrival. A block can now finish with zero requests. Hold the scores, arrival trace, service parameters, and per-transaction failures fixed.

| OvA on the 59,054 final arrivals | Compulsory | Optional | Optional minus compulsory |
|---|---:|---:|---:|
| Requests | 11,811 | 4,841 | −6,970 (−59.01%) |
| FP | 755 | 746 | −9 |
| FN | 1,991 | 1,993 | +2 |
| Decision loss | 10,710 | 10,711 | +1 |
| Scenario cost | 10,837.22 | 10,765.94 | −71.29 |
| Mean latency, ms | 0.154 | 0.110 | −0.044 |

The eleven changed actions removed nine legitimate alerts and allowed two additional frauds to pass. The unrounded scenario-cost difference was approximately −71.2863. Per 1,000 arrivals, the paired 95% intervals were [−0.196, +0.281] for decision loss and [−1.430, −0.923] for scenario cost. Among device alerts that OvA released, the fraud rate crossed the 16.67% decision boundary between development (309/2,067, 14.95%) and final (373/2,052, 18.18%). The direction of the release decision became less favorable as that group changed. The full comparison is under `comparison.budget_ablation` in `e2_evidence.json`.

## 5. E3. Isolate the scorer, transaction history, and the value of a server call

### Model and feature specification

The adjusted logistic device flags a raw score strictly above 0.8702601358598498. Train one shared classifier on all FIT rows, and two separate classifiers on transactions passed or flagged by that adjusted device. The specialist training populations have 283,585 passes and 11,685 flags. Their VALIDATION calibration populations have 56,838 passes and 2,216 flags. The shared classifier and calibrator use the whole corresponding slices. The two specialist training groups contain 7,868 and 2,026 frauds, respectively. The HGB receives numerical float32 arrays, including the category codes.

| Step | Exact implementation |
|---|---|
| Boosting | `sklearn.ensemble.HistGradientBoostingClassifier(max_iter=110, learning_rate=0.08, max_leaf_nodes=31, max_bins=128, min_samples_leaf=50, l2_regularization=5.0, early_stopping=False, random_state=307)`. Use scikit-learn 1.5.2 defaults for remaining parameters. |
| Calibration | Fit `LogisticRegression(C=1000, max_iter=300, random_state=307)` on each model's one-dimensional VALIDATION `decision_function`. The probability is sigmoid(slope × margin + intercept). A stored decision score can be centered by subtracting logit(1/6). |
| Two history keys | Use raw `(card1, card2)` and `(card1, card2, addr1)`. These are anonymized groups. Their correspondence to a person, a physical card, or a household is unknown. |
| Five features per key | log1p transaction counts in one and seven days, log1p seconds since the last transaction, current log1p(amount) minus its prior seven-day group mean, and that deviation standardized by the past standard deviation. Require at least three observations for standardization and floor the standard deviation at 0.1. This adds ten features to the current 14. |
| Time and missingness | Query `[t − width, t)` before inserting any transaction at time t. A missing key gives five NaNs. A valid unseen key gives zero counts and three NaNs. The most recent previous event can still define the time gap after it leaves the seven-day window. All history uses transaction attributes without fraud labels. |
| Value of a call | On CALIBRATION, estimate the reduction in device loss from the specific server using raw device score, amount, edge action and product. Parent cells cross device-score quantiles 0.10, 0.25, 0.45, 0.65, 0.80, 0.90, 0.95, 0.98, and 0.99 with amount quartiles and binary device action. Child cells add product. Shrink parents toward the global mean and children toward their parent, each by 80 observations. Net value is `(1 − reply-loss probability) × expected loss reduction − request cost − delay cost per ms × (network ms + service ms)`. On POLICY choose the lowest scenario cost, then the fewest calls. Candidate cutoffs include zero, the nonnegative training-score quantiles 0.50, 0.75, 0.85, 0.90, 0.95, 0.975 and 0.99, and a cutoff above the observed maximum. |
| Routing thresholds | Stored optional OvA 0.006216566836916425, 14-field value router 0.13088157816036372, and 24-field value router 0.1426221882167111. The scoring code, selector features and frozen operating points are in `e3_history/`. |
| Experimental controls | Cross the 14- and 24-field servers with the different selectors. Repeat with identical call opportunities and 4,724 calls. Recreate history using only confirmed calls delayed one hour. Compare frequency, gap and amount-deviation features separately. |

### Live thresholds versus a fixed number of reviews

Server rows in the next two tables use the recorded median service regime (`measured50`). Costs for the local rows use the archived local timing. The `common` equal-clock and `stress95` alternatives are recorded separately in `evaluation.roles.FINAL.modes`.

| Final arrival-time decision rule | Requests | Reviews | TP | FP | FN | Scenario cost, reference clock |
|---|---:|---:|---:|---:|---:|---:|
| Original logistic device | 0 | 3,018 | 593 | 2,425 | 1,620 | 10,527.69 |
| Threshold-adjusted logistic | 0 | 1,999 | 467 | 1,532 | 1,746 | 10,264.69 |
| 14-field server, its value router | 4,063 | 1,726 | 493 | 1,233 | 1,720 | 9,877.71 |
| 24-field server, its value router | 3,880 | 1,752 | 488 | 1,264 | 1,725 | 9,932.11 |
| Two local 14-field specialists, base threshold | 0 | 1,808 | 546 | 1,262 | 1,667 | 9,601.42 |
| Two local specialists, development-matched adjusted-device review volume | 0 | 2,125 | 595 | 1,530 | 1,618 | 9,624.42 |
| Two local specialists, development-matched original-device recall | 0 | 1,965 | 563 | 1,402 | 1,650 | 9,656.42 |
| Two local specialists, development-matched original-device review volume | 0 | 3,294 | 794 | 2,500 | 1,419 | 9,599.42 |
| Shared local 14-field model, base threshold | 0 | 1,681 | 533 | 1,148 | 1,680 | 9,552.63 |
| Shared local model, development-matched adjusted-device review volume | 0 | 2,104 | 606 | 1,498 | 1,607 | 9,537.63 |
| Shared local model, development-matched original-device review volume | 0 | 3,255 | 799 | 2,456 | 1,414 | 9,530.63 |

Against the threshold-adjusted logistic device, the shared model at its base threshold used 318 fewer reviews and found 66 additional frauds. Reference-clock cost fell by 712.07 units. The three-day block 95% interval for the difference per 1,000 arrivals was [−18.45, −5.17]. The reference host measured 0.033 ms of additional median inference for the shared model and 0.029 ms for the specialist path. Their CPU inference files occupied 211.2 KiB and 422.5 KiB, respectively.

For the matched-volume diagnosis, use the 1,999 final flags produced by the preset adjusted-logistic threshold as the reference list. Rank all final boosted scores by descending score and increasing transaction ID retrospectively to fill exactly 1,999 slots. The adjusted logistic device found 467, the specialists 576, and the shared model 587. The shared-model and logistic lists overlapped on 1,039 reviews. Of the 960 incoming choices, 236 were frauds. Of the 960 displaced choices, 116 were frauds. Thus `236 − 116 = 120` explains the increase from 23.36% to 29.36% review precision. At the original device's 3,018 slots the counts were 593, 762, and 776 in the same order.

### What the extra history and the router contributed

Within transactions passed by the adjusted device, use `floor(0.01 × 59054) = 590` available reviews per whole period. The 14-field specialist and the 24-field specialist found 169 versus 178 frauds on POLICY, 169 versus 144 on development, and 187 versus 167 on FINAL. In the final comparison, both chose 357 transactions in common. Among the 233 unique choices on each side, the current-fields model found 53 frauds and the history model found 33. The history increment was −0.339 frauds per 1,000 total arrivals, with a reranked three-day-block interval of [−0.662, −0.065]. Average precision over the full allowed population rose from 0.136 to 0.138. The upper tail contained the loss in fraud capture that determined this review decision.

Using frequency only, gaps only, or amount deviations only gave 169, 172, or 158 final captures, respectively, against the current-fields specialist's 187. Capture on transactions with a missing detailed key fell from 98 to 66 when all history fields were added. Capture among complete keys increased by 12. A post hoc fallback to the current-fields model for missing keys found 158. This selection rule was evaluated on the slice that motivated it.

| Server and selector | Final requests / on time | New / displaced frauds relative to the adjusted device's live decisions | Frauds at 1,999 retrospective reviews | Scenario cost |
|---|---:|---:|---:|---:|
| 14 fields, original selector | 4,841 / 4,750 | 71 / 113 | 502 | 10,007.35 |
| 14 fields, 14-field value selector | 4,063 / 3,981 | 129 / 103 | 522 | 9,877.71 |
| 14 fields, history value selector | 3,880 / 3,804 | 129 / 103 | 521 | 9,887.84 |
| 24 fields, original selector | 4,841 / 4,750 | 52 / 114 | 516 | 10,086.66 |
| 24 fields, 14-field value selector | 4,063 / 3,981 | 122 / 101 | 535 | 9,918.99 |
| 24 fields, history value selector | 3,880 / 3,804 | 122 / 101 | 528 | 9,932.11 |

Holding the server fixed, its learned value selector lowered scenario cost by 129.64 or 154.54 for the current-fields and history servers. Three-day 95% intervals per 1,000 arrivals were [−3.70, −0.86] and [−4.53, −0.80]. At exactly 4,724 requests on matching eligible blocks, selector changes reduced costs by 57.72 and 68.74, with intervals [−2.27, +0.15] and [−2.64, +0.15]. Captures rose from 459 to 483 and from 458 to 487. For the history server, restricting history to confirmed calls observed one hour later kept calls at 3,880, reduced captures from 488 to 477, and increased cost by 82.84. Its interval per 1,000 arrivals was [−0.88, +3.66]. `e3_history/evidence.json` retains every policy, timing regime, operating point, common miss, and feature ablation.


## 6. E4. Allocate a capped daily review queue

Use the shared 14-field classifier and Platt calibration from E3. For each earlier native split `j = 3, 4, 5` and `n = 590540`, fit on rows `[0, n(2j−3)//20)`. Calibrate from that fit stop up to `n(j−1)//10`. Use the following 10% of rows for prior scores and arrival counts. Evaluate `[nj//10, n(j+1)//10)`. In these expressions `//` is integer floor division after multiplication. On the later fixed model, start after seven complete prior days are available following calibration. Replay continuously from row 376,949 across all four later reporting slices. Its first slice, `older_cal`, is [376949, 413378). The external experiment trains the same HGB and one-dimensional Platt calibrator locally on the schema and chronological boundaries in §2. It supplies the eighth labeled comparison.

| Early IEEE run | Fit rows | Platt calibration rows | Score/arrival warm-up rows | Evaluation rows |
|---|---|---|---|---|
| 30% to 40% | [0, 88581) | [88581, 118108) | [118108, 177162) | [177162, 236216) |
| 40% to 50% | [0, 147635) | [147635, 177162) | [177162, 236216) | [236216, 295270) |
| 50% to 60% | [0, 206689) | [206689, 236216) | [236216, 295270) | [295270, 354324) |

For day d, set `cap(d) = floor(0.034 × arrivals in [d−7,d) / 7 + 0.5)`. Within each hour, process arrivals in original order. Select only scores strictly above the applicable threshold, up to the remaining places. Count all transactions on a date when enforcing its limit, including earlier arrivals if the reported slice starts partway through that date. Scores are calibrated log odds for this comparison.

| Rule | Threshold and timing |
|---|---|
| A, fixed daily rank cutoff | Use all scores in the previous three complete days. Target `round(0.034 × reference count)` reviews. Choose the closest attainable count by cutting between adjacent unique scores. Preserve ties. The cutoff utility handles empty, all-selected and none-selected references explicitly. |
| B, fixed cutoff and probability floor | Use the larger of A's cutoff and `logit(1/6) = log(1/5)`. A transaction at the threshold is passed. |
| C, hourly allocation and floor | At each hour, obtain reference scores from that hour to midnight on each of the preceding three days. Target `3 × remaining slots today` on that reference set. Use the larger of the resulting cutoff and the same probability floor. |
| D, hourly allocation without a floor | E5 control. Follow C's hourly reallocation and hard cap and omit the absolute probability floor. |

Each policy cell below reports reviews / frauds captured / decision loss. Loss differences are computed from unrounded integer counts.

| Evaluation window | Arrivals / frauds | A | B | C | B−A loss | C−B loss |
|---|---:|---:|---:|---:|---:|---:|
| IEEE 30% to 40%, refit | 59,054 / 2,532 | 1,849 / 571 / 11,083 | 548 / 248 / 11,720 | 548 / 248 / 11,720 | +637 | 0 |
| IEEE 40% to 50%, refit | 59,054 / 2,336 | 1,809 / 433 / 10,891 | 1,809 / 434 / 10,885 | 1,873 / 468 / 10,745 | −6 | −140 |
| IEEE 50% to 60%, refit | 59,054 / 2,094 | 1,847 / 471 / 9,491 | 1,847 / 471 / 9,491 | 1,905 / 480 / 9,495 | 0 | +4 |
| Fixed model, after calibration | 36,429 / 1,679 | 1,070 / 368 / 7,257 | 1,064 / 368 / 7,251 | 1,133 / 378 / 7,260 | −6 | +9 |
| Fixed model, POLICY | 59,054 / 2,061 | 1,799 / 526 / 8,948 | 1,620 / 517 / 8,823 | 1,657 / 532 / 8,770 | −125 | −53 |
| Development | 59,054 / 1,851 | 1,797 / 475 / 8,202 | 1,558 / 445 / 8,143 | 1,546 / 446 / 8,125 | −59 | −18 |
| Final historical | 59,054 / 2,213 | 1,825 / 526 / 9,734 | 1,650 / 523 / 9,577 | 1,646 / 525 / 9,561 | −157 | −16 |
| External, source-specific model | 30,583 / 1,398 | 902 / 36 / 7,676 | 0 / 0 / 6,990 | 0 / 0 / 6,990 | −686 | 0 |

The final B−A difference was −157 units with a three-day-block 95% interval per 1,000 arrivals of [−4.97, −0.54]. B reviewed 81 transactions that A passed, including 45 frauds. A reviewed 256 that B passed, including 48 frauds. This explains the three fewer frauds found and 175 fewer reviews. A exhausted its capacity ahead of 136 otherwise eligible arrivals, including 63 frauds. On development those counts were 292 and 46. C−B on final data was −16 with interval [−1.19, +0.41]. At 30% to 40% of the IEEE timeline, B−A was +637 with interval [+4.08, +16.28].

The external scorer gave mean probability 4.77% against 4.57% prevalence, ROC-AUC 0.5038, and maximum probability 5.72%. An absolute floor of 16.67% yielded zero reviews and zero captures for B and C. Their 6,990 loss units equal five times all 1,398 frauds. A deployment decision based solely on this loss would overlook that no case was investigated.

Three additional diagnostics are available in the E4 release.

| Diagnostic | What was held constant | Observed result |
|---|---|---|
| Server value under equal local capacity | Same daily slots, model-specific selector, measured-median and stressed timing | On final data the local rank captured 523 at 1,650 reviews. Selective 24-field routing placed 387 calls, received 376 or 332 on time, and captured 518 or 519. Under the median clock its arrival-time decision used 1,733 reviews to capture 535, an extra 83 reviews. A current-fields-only server had zero positive-value selective calls. |
| Delayed-label calibration | Adjust the log-odds intercept from the last 28 days of available outcomes. Shrink by 100 observations and cap the odds change at a factor of three. Evaluate 0-, 7- and 30-day delays. | At seven days, adjustment versus B found 320 more frauds and cut loss by 736 in the first refit. On final data it found 60 fewer and increased loss by 248. External reviews stayed at zero. In a separate monitoring comparison, Brier on 343 B-only cases went from 0.2255 to 0.2317, and on 942 A-only cases from 0.1371 to 0.1384. |
| Cost and capacity sensitivities | Rescore the same decisions at FN weights 2, 5, 10, and 20 and extra review costs 0, 0.1, and 0.5 | `cost_and_labor.csv` records each scenario. `daily_results.csv` records the limit, utilization, first exhaustion time, later eligible arrivals, and missed frauds. C's post-exhaustion opportunities use B's fixed cutoff for a stable comparison. |

## 7. E5. Policy selection, delayed labels, training size, and one relational feature

### 7.1 Give competing policies the same information

Replay the actions A through D on fully labeled historical streams so their past losses can be reconstructed. On evaluation day d under label delay L (7 or 30 days), use complete days in `[d−L−28, d−L)`. If fewer than seven eligible complete days exist, both adaptive selectors use A. Forecast scores and arrival features used for today's choice remain chronological. The retrospective comparison assumes that fraud status eventually becomes available for every historical transaction, including transactions passed by all policies. L governs daily policy selection. The original boosters and calibrators retain their historical fit windows. Section 7.3 separately checks whether all of their calibration labels had matured.

| Selector | Daily action |
|---|---|
| `Q_shared` | Normally use C. Switch to D if fewer than 1.7% of arrivals exceeded p = 1/6 in the preceding seven complete days and a one-sided 90% Wilson lower bound for precision in the top 3.4% of the mature reference scores exceeds 1/6. For the top group use the nearest integer count with minimum one. The Wilson z value is 1.281551565545. |
| `simple_shared` | Choose the least cumulative FP + 5 FN among A, B and C over the same mature reference days. Resolve ties in the order A, B, C. |
| `simple_four` | Use the same empirical loss selector with D also available. `Q_legacy`, `simple_legacy` and `Q_shared_raw` preserve alternative initialization and history rules for diagnosis. |

Triples below are reviews / TP / decision loss. Δ is Q minus simple loss. Negative favors Q.

| Scoring model and rows | Delay | Q | Simple | Δ |
|---|---:|---:|---:|---:|
| Original seven IEEE windows, 390,753 rows | 7 days | 11,562 / 3,391 / 65,046 | 11,452 / 3,342 / 65,230 | −184 |
| Same seven windows | 30 days | 11,599 / 3,343 / 65,371 | 11,605 / 3,339 / 65,401 | −30 |
| Earliest refit frozen, same 390,753 rows | 7 days | 12,563 / 3,054 / 68,069 | 12,064 / 2,995 / 67,924 | +145 |
| Same frozen model and rows | 30 days | 12,376 / 2,999 / 68,212 | 12,064 / 2,995 / 67,924 | +288 |
| Earliest refit frozen continuously, 413,378 rows | 7 days | 13,364 / 3,238 / 72,121 | 12,733 / 3,158 / 71,970 | +151 |
| Same full continuous run | 30 days | 13,177 / 3,183 / 72,264 | 12,733 / 3,158 / 71,970 | +294 |

The original seven windows contained 14,766 frauds. With seven-day labels Q used 110 additional reviews and captured 49 additional frauds. The 95% intervals for Δ per 1,000 transactions were −0.471 [−1.125, +0.081] at seven days and −0.077 [−0.256, +0.018] at 30 days. With unequal historical warm-up, the corresponding original comparisons were −228 and −9. Allowing the simple selector to use D gave losses of 65,231 and 65,401. Always using A cost 65,606 and always using C cost 65,676.

At seven days, the first refit accounted for −98, the third for +16, and the fixed-model POLICY window for −102. The other four contributed zero. At 30 days, development contributed −2 and final contributed −28. The entire difference at either delay arose on days with 7 to 27 mature days of history. With a 30-day delay, 285,060 arrivals had fewer than seven mature days, so both policies used A. All 28 reference days were available for 111,079 arrivals at seven days and 43,661 at 30 days. Their respective policy totals matched. In an exploratory subgroup of the long frozen run, 13 dates with 28 mature days and a floor-exceedance rate of at least 1.7% contained 41,602 arrivals. Q saved 362 reviews but missed 115 more frauds, increasing loss by 328.

### 7.2 Match transactions, dates, and daily caps

Match the 390,753 rows by `(window, day, transaction count, fraud count)` across 137 window/day fragments. The continuous 413,378-row evaluation spans 139 dates and includes those rows. For each matched date compute Q minus simple under each scoring configuration and resample the paired differences together.

| Delay | Matched frozen Δ | 95% interval per 1,000 | Change in Δ when the model is frozen | Paired 95% interval for that change per 1,000 |
|---|---:|---:|---:|---:|
| 7 days | +145 | [−0.836, +1.656] | +329 | [−0.348, +2.112] |
| 30 days | +288 | [−0.415, +1.980] | +318 | [−0.330, +2.041] |

Over the entire frozen period, Δ per 1,000 was +0.365 [−0.862, +1.700] at seven days and +0.711 [−0.442, +1.966] at 30 days. The point estimates changed sign on identical transactions when the scorer was frozen. Both intervals for the change include zero.

Two adjacent-model reporting boundaries split calendar days 64 and 84. Across the full calendar days, Q and simple respected the cap. Summing separately replayed slices for fixed D allocated 106 slots on day 64 against its limit of 104. Removing the last two arrivals selected over the limit removed two legitimate reviews. Seven-window D totals changed from 13,091 / 3,548 / 65,633 to 13,089 / 3,548 / 65,631. Excluding both boundary dates leaves 383,086 arrivals and Q−simple loss differences of −195 and −30. The supplied boundary file preserves both calculations.

### 7.3 Audit maturity of the upstream calibration labels

For evaluation day d, last calibration-label transaction day c, and delay L, require `c < d−L`. The first eligible day is c+L+1. The table counts evaluation rows that arrived earlier. This audit uses the original IEEE timestamps and the exact final calibration row for each model.

| Window | Evaluation rows | Last calibration day c | Earlier than full 7-day maturity | Earlier than full 30-day maturity |
|---|---:|---:|---:|---:|
| 30% to 40% refit | 59,054 | 26 | 0 | 35,287 |
| 40% to 50% refit | 59,054 | 44 | 0 | 31,636 |
| 50% to 60% refit | 59,054 | 64 | 0 | 38,371 |
| Fixed model, after calibration | 36,429 | 101 | 0 | 36,429 |
| Fixed model, POLICY | 59,054 | 101 | 0 | 34,617 |
| Development | 59,054 | 101 | 0 | 0 |
| Final | 59,054 | 101 | 0 | 0 |
| Total | 390,753 | | 0 | 176,340 |

At 30 days, the 176,340 early arrivals (45.13%, 7,065 frauds) yielded identical Q and simple totals of 5,300 reviews, 1,566 TP, and 31,229 loss. On the 214,413 arrivals with fully mature calibration labels (7,701 frauds), Q gave 6,299 / 1,777 / 34,142 and simple gave 6,305 / 1,773 / 34,172. The entire observed −30 arose in this latter group. Refitting every upstream model with only the labels actually mature on the earlier dates would be a separate experiment.


### 7.4 Separate training size, the age of the model, and calibration

At each of three refit dates, use the last 88,581 rows before the fit stop in §6 as the common training population. Sample proportionally by observed calendar day without using labels. Within each date take prefixes of the same random permutation so the 40,000-row set is nested inside the 80,000-row set. Use seeds 307, 617 and 911, giving 18 fits (three dates × two sizes × three seeds). Within a pair, hold the encoder, booster settings, calibration rows, evaluation transactions and timestamps fixed. Also carry the earliest model, encoder and calibration forward on each later window. Metrics below are means over the three seeds.

| Evaluation window, contemporaneous fit | ROC-AUC, 40k / 80k | Frauds in top 3.4%, 40k / 80k | Share above p = 1/6, 40k / 80k | C loss, 80k minus 40k |
|---|---:|---:|---:|---:|
| 30% to 40% | 0.7445 / 0.7582 | 607.7 / 631.7 | 0.77% / 0.95% | −141.0 |
| 40% to 50% | 0.7104 / 0.7230 | 429.0 / 453.0 | 3.54% / 3.87% | −119.0 |
| 50% to 60% | 0.7378 / 0.7456 | 472.0 / 455.3 | 4.60% / 5.51% | −54.7 |

In the last window, a larger model training sample improved overall AUC but reduced the precision of the 2,008 highest-ranked cases from 23.51% to 22.68%. Brier rose from 0.03252 to 0.03357. The chronological C rule still found ten more frauds on average. C's loss improved in all three seeds in the first window and in two seeds apiece in the next two. Only the first window's three-day interval lay fully below zero. For the frozen earliest 80k model, top-3.4% precision went from 31.46% to 22.34% to 21.46%. Only 0.95%, 0.91%, and 1.17% of scores exceeded the floor. A recently fitted and calibrated 80k model put 3.87% and 5.51% above the floor on the two later windows.

Two controlled changes distinguish ranking from the scale of predicted probabilities. On the earliest 80k fit with seed 307, subtracting log(2) from every log odds left ROC-AUC at 0.7645 and the top-3.4% capture at 646. C changed from 545 reviews and 241 captures to 181 reviews and 100 captures. In a separate within-day permutation of labels at fixed scores, C still issued 545 reviews and found 22 frauds.

Keep the original booster, then replace only the Platt slope and intercept using the more recent calibration segment. Finally train a recent booster and calibrate it on the same segment. The table gives average C loss for 80k training rows and three seeds.

| Evaluation window | Earliest booster and calibration | Earliest booster, recent calibration | Recent booster and calibration | Effect of changing only calibration |
|---|---:|---:|---:|---|
| 40% to 50% | 11,237.3 | 11,053.3 | 11,007.0 | Loss −184.0, reviews +1,302.0, TP +247.7 |
| 50% to 60% | 10,090.7 | 9,869.7 | 9,658.3 | Loss −221.0, reviews +1,135.0, TP +226.0 |

The calibration-only loss intervals per 1,000 arrivals were [−6.08, −0.26] and [−9.78, +1.58]. The monotone recalibration preserved ranking and AUC, while its scale changed which arrivals cleared the floor. Dividing loss saved by additional reviews gives break-even extra review costs of about 0.141 and 0.195 units relative to a false-positive cost of one. With recent calibration already applied, retraining the booster yielded further point differences of −46.3 and −211.3. Both intervals included zero. In the 40k control on the 40% to 50% window, the additional booster refit increased C loss by 33.7.

### 7.5 Test one address and card relationship at the same daily review volume

The fifteenth field is `log1p(distinct complete (card1, card2) pairs previously seen at addr1 in [t−7 days, t))`. Use −1 for a missing current address and 0 for a known address value with no qualifying history. Exclude incomplete historical card pairs. Query every event at a tied time before inserting any of them. Verify 119 cases by direct counting and independently recompute the first 12,007 rows. Fit the same HGB on the same 283,585 device-passed training rows and calibrate on the same 56,838 passed validation rows. The retrained 14-field scores differed from the saved incumbent by less than `4.45e-16` at maximum.

Define K as 1% of all arrivals in the slice rounded down. Limit candidates to device-passed transactions. Up through each calendar day, let N be cumulative total arrivals in the slice. The day's slots are `floor(N_end/100) − floor(N_start/100)`. Rank by descending score, then increasing transaction ID. Both models get exactly the same K on each date.

| Window | Slots | 14-field TP | 15-field TP | Incoming frauds | Displaced frauds | Net TP |
|---|---:|---:|---:|---:|---:|---:|
| POLICY | 590 | 161 | 157 | 17 | 21 | −4 |
| Development | 590 | 152 | 142 | 21 | 31 | −10 |
| Final | 590 | 176 | 167 | 25 | 34 | −9 |
| Total | 1,770 | 489 | 466 | 63 | 86 | −23 |

There were 371 different choices on each side. Net fraud capture was −0.130 per 1,000 total arrivals with a three-day interval of [−0.284, +0.029]. Pooling all 590 slots for a period instead of fixing daily quotas gave 14-field versus 15-field captures of 169/162, 169/159, and 187/162. In the complementary arrival-time 1% review queue, the current-fields model issued 1,509 reviews and found 452 frauds. Adding the relationship produced 1,501 reviews and 430 frauds. These complementary queues cannot simply be added to the existing 3.4% budget. The prespecified gate required positive net capture both across the matched daily tests and on final data. The 15-field server timing experiment therefore ended at the feature test.

### 7.6 Additional historical data, external data and the official future stream

| Population | Result | Interpretation |
|---|---|---|
| Early IEEE 20% to 30% | 59,054 rows, 2,200 frauds. Train on the first 5%, calibrate on the next 5%, warm up on the next 10%. At seven days Q and simple each produced 1,563 reviews / 421 TP / 10,037 loss. A gave 1,849 / 505 / 9,819. At 30 days both selectors matched A. | Disjoint from the seven policy windows. These rows previously belonged to the parent project's training history. |
| External held-out purchases | Of 30,583 rows, both adaptive selectors chose zero reviews and incurred 6,990 loss at seven days. At 30 days, each issued 295 reviews, found 12 frauds and incurred 7,213 loss. | Tests how the decision rules behave with a separately fitted external scorer. It does not estimate transfer performance of IEEE-trained weights. |
| Official IEEE future | After the 20,825 warm-up arrivals, A/B/C/D selected 14,601 / 13,091 / 13,294 / 16,145 of 485,866 arrivals over 175 observed dates. Each had zero daily cap violations. B added 808 cases and displaced 2,318 relative to A. | The official transaction file supplies inputs and no outcome column. Fee, case completion, fraud capture, precision, financial loss, and recovery were unobserved. |
| Adaptive workload on official data | With pre-gap labels reset, Q and simple each selected 14,601 under both delays. Carrying eligible pre-gap history produced 14,601 for each at seven days and 14,504 / 14,506 for Q / simple at 30 days. Thirteen dates had at least seven mature pre-gap days in the 30-day scenario. | The user confirmed that no additional follow-up fraud labels or operational case or recovery records exist for this analysis. These are workload counts. |

Count distinct labeled IEEE rows before combining reports. The original seven windows cover 390,753 rows. Adding the disjoint earlier 59,054 gives 449,807. The continuous frozen evaluation covers all seven windows and another 22,625 warm-up rows after the 60% boundary. The union of all three designs is 472,432 distinct rows, [118108, 590540). Treat alternative delays, models, and policies on these same rows as paired scenarios. The external and official populations have separate denominators.

## 8. Statistical interpretation and parent-project benchmarks

| Estimate | Resampling and scope |
|---|---|
| E1 and E2 paired loss | Pair decisions by transaction, aggregate by transaction day, and bootstrap days 2,000 times. There are 21 development days and 22 final days. Per-route FPR uses descriptive Wilson 95% intervals. |
| E3 top-1% specialist history effect | Draw circular three-day blocks 1,000 times, seed 7121. In each replicate recompute K by flooring 1% of the resampled total arrivals and rerank the eligible rows. K was 590 in the original sample. Counts at K=1,999 or 3,018 in §5 are descriptive counts on the original sample. |
| E3 preset actions and costs | For fixed transaction actions aggregate the paired differences by day. Draw 3,000 circular three-day block replicates with seed 1663. The one-day analysis uses 2,000 replicates. |
| E4 queue comparisons | Use paired circular blocks of 1, 3 and 7 days with 2,000 replicates, seed `2606 + block length`. The primary interval uses three days. Report losses and counts per 1,000 transactions. Cost-ratio sensitivity revalues the fixed decisions. |
| E5 policy, training and feature comparisons | Combine fragments that share a model and calendar day. Resample circular blocks within consecutive days sharing a model. Use 4,000 replicates, seed `260626 + block length`, with three-day primary blocks and one- and seven-day sensitivity. Sample-size comparisons first average each day's paired difference over the three seeds. |

These intervals describe conditional variation across observed dates with fixed study specifications. Repeated exploratory comparisons received no family-wide multiplicity adjustment. Several experiments reuse the historical final slice. Rank-based captures, chronological flags, simulated server deadlines, and later unlabeled workload each answer a different question.

The parent program is “DeviceGuard-ML: Reliability-First Fraud Risk Modeling Under Temporal Shift, Edge Constraints, Privacy, and Operational Review Budgets.” Its portfolio tag is `deviceguard-portfolio-2026-09` with snapshot `046e2974f7a8cd06907b28e6955973beaabdcfe9`. The G6 base source was `cb639e13f43dc06d7eea09cc444452a32584d54a` and the G6 research commit through E3 was `09e190728f563077f54751bcf742b8b5d61f3c55`. The companion includes the relevant source, model exports, later E4/E5 protocols and results, and `source/deviceguard/LICENSE`. [DeviceGuard-ML repository](https://github.com/ReviveCoding/deviceguard-ml)

| Parent result | Population and interpretation | Retained report under `evidence/parent/reports/` |
|---|---|---|
| V7 portable XGBoost | Top 590 of the historical 59,054 contained 221 frauds. Review precision was 37.46%, prevalence 3.747%, and recall about 9.99%. | `v7_ops/FINAL_OPERATIONAL_DEEPDIVE.md` |
| V7 compact MLP | After calibration Brier went from 0.075590 to 0.033624, ECE from 0.142876 to 0.002476, and AP from 0.166082 to 0.152015. The E1 edge asset is the earlier V6 logistic model. | `v7/CALIBRATION_REPORT.md` |
| V5 restricted feature set | CatBoost AP 0.191319. Its difference from TabPFN-3 was +0.010382, with 95% interval [−0.003963, +0.025244]. | `v5/FINAL_TECHNICAL_REPORT.md` |
| V4 full feature set | XGBoost AP 0.5798 under the full-feature contract and its own evaluation protocol. | `v4/IEEE_CIS_RESULTS.md` |

The E1 to E5 runner uses the actual frozen edge and forest exports, fits the G6 calibrators, and retrains the E3 through E5 study boosters. The four parent reports document their own searches and metrics. Their complete historical training pipeline and the missing V5 source matrix cannot be recovered by rerunning E1 through E5. Methodological references for the use of conditional errors and cost-sensitive delegation are listed below. G6 measures two machine routes. Performance of human investigators would require separate outcomes and service-time observations. [Verma and Nalisnick, Calibrated Learning to Defer with One-vs-All Classifiers](https://proceedings.mlr.press/v162/verma22c.html) · [DeCCaF](https://arxiv.org/abs/2403.06906) · [Fraud Dataset Benchmark](https://github.com/amazon-science/fraud-dataset-benchmark)


## 9. Follow a result from source to output

| Stage | Code and fixed evidence in the package | Files to inspect in your run |
|---|---|---|
| E1 | `source/deviceguard/research/g6_routing/` contains `assets.py`, `risk.py`, `replay.py`, `transport.py`, `run.py`, `verify.py`, `forest.c`, `freeze.json` and `results.json`. Export fixtures are in `source/deviceguard/ci/coreml/`. | `$RUN/data/e1_confirm/` contains `feature_rules.json`, arrays, the new `freeze.json`, `final_ledger.npz` and `reproduced.json`. `all_request_policy_results` gives the ten policy rows. |
| E2 | `rebuild_v5_inputs.py`, `encoding_replay.py` and `e2_evidence.json` in the E1 code directory, plus `source/deviceguard/src/deviceguard/{v4_data,v5_protocol}.py` | `$RUN/data/e2_rebuild/reconstruction.json` and `$RUN/data/e2_paired/comparison.json` |
| E3 | `source/deviceguard/research/g6_routing/e3_history/` contains `history_inputs.py`, `specialists.py`, `fit_models.py`, `routing.py`, `evaluate.py`, `controls.py`, `equal_calls.py`, `operating_points.py`, `profile_service.py`, `verify_study.py`, `histogram.c` and reference `evidence.json`. | `$RUN/data/e3_history/` contains `history.npy`, `scores.npz`, `model_receipt.json`, `evaluation.json`, `controls.json`, `equal_calls.json`, `operating_points.json`, `study.json` and individual model files. |
| E4 | `evidence/E4/reproduce/` contains `protocol.json`, `core.py`, `evaluate_policies.py`, `evaluate_routing.py`, `verify_scores.py`, `calibration_sensitivity.py` and `check_bundle.py`. `evidence/E4/data/` holds five published JSON files. | `$RUN/data/e4_capacity_validation/work/` contains `native.json`, `external.json`, `diagnostics.json`, `routing.json` and `calibration_sensitivity.json`. |
| E5 | `evidence/E5/reproduce/` contains `protocol.json` and `followup_protocol.json`, plus `common.py`, `policies.py`, `run_policies.py`, `size_time.py`, `relations.py`, `official_workload.py`, `followup.py`, `boundary_caps.py`, both table scripts and `check_bundle.py`. | `$RUN/E5/results/` contains the seven generated files `provenance.json`, `policy_daily.json`, `size_time.json`, `relations.json`, `official.json`, `followup.json`, and `boundary_caps.json`. `previous_routing_reference.json` is a cross-reference to E4. Eleven CSVs go to `$RUN/E5/tables/`. |
| Parent, original exhibits and audits | `evidence/parent/reports/` contains the four parent studies. `evidence/original_reports/` contains the original E1 to E3 PDFs. `evidence/E4/RESULTS_KO.md` and `evidence/E5/RESULTS_KO.md` are the archived original reports. `evidence/reproduction/` contains `raw_archive_replay.json` and `verification_audit.json`. | `$RUN/g6-reproduction.json` gives your own stage receipt. Compare its evidence fingerprints with the source artifacts and independent checks. |

### Full-precision results by question

| Question | E4 CSV under `evidence/E4/tables/` | E5 CSV under `evidence/E5/tables/` |
|---|---|---|
| Review, capture, loss, and uncertainty | `policy_results.csv`, `paired_intervals.csv`, `daily_results.csv` | `policy_outcomes.csv`, `paired_policy_differences.csv` |
| Ranking, score distribution, label availability and timing | `calibration.csv`, `delayed_adjustment.csv`, `history.csv` | `history_and_low_score.csv`, `continuous_frozen_scarcity.csv`, `score_and_label_controls.csv` |
| Training size, date and recalibration | | `training_size_and_time.csv`, `paired_training_effects.csv`, `calibration_versus_refitting.csv` |
| Routing, scenario costs, relation-feature swaps | `routing.csv`, `cost_and_labor.csv` | `relational_feature.csv`, `relational_feature_whole_window.csv` |
| Official future workload | `future_workload.csv` | `official_workload.csv` |

Regenerate the nine E4 tables and the E5 matched-date comparison directly from the new aggregates. The program compares all E4 cells to the supplied tables and checks four published E5 matched contrasts. Its matched-date checks reject duplicate fragments and differences in paired row or fraud counts.

```bash
"$ENVROOT/main/bin/python" -B rebuild_tables.py \
  --e4-data "$RUN/data/e4_capacity_validation/work" \
  --e5-results "$RUN/E5/results" --out "$RUN/checked_tables"
"$ENVROOT/main/bin/python" -B audit_claims.py --run-root "$RUN" \
  > "$RUN/independent-numeric-checks.json"
```

The first command ends with `PASS: nine E4 tables and four E5 matched-date contrasts.` The second computes the E3 row-level rankings and swaps, the E5 maturity counts, and the matched uncertainty intervals. Compare its JSON document with `independent_numeric_checks` in `evidence/reproduction/verification_audit.json`. With only the saved evidence, use the commands below. An additional option, `audit_claims.py --transaction-dt PATH`, uses a verified E1 timestamp array for the date-based checks.

```bash
python3.11 -B rebuild_tables.py --out "$HOME/g6-reference-tables"
python3.11 -B audit_claims.py
```

### Record a fresh clock on another machine

Run E1 with its frozen clock for scientific parity. For new host measurements, run the commands below in a separate folder. Omitting `--frozen-clock` measures the worker and TCP timings, so the resulting call schedule and decisions can change.

```bash
G6CODE="source/deviceguard/research/g6_routing"
FRESH="$HOME/g6-fresh-clock"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS=1 NUMEXPR_MAX_THREADS=1
mkdir -p "$FRESH"
"$ENVROOT/main/bin/python" -B "$G6CODE/run.py" \
  --archive "$IEEE_ZIP" --out "$FRESH" --summary "$FRESH/measured.json"
"$ENVROOT/main/bin/python" -B "$G6CODE/verify.py" \
  --out "$FRESH" --summary "$FRESH/measured.json"
"$ENVROOT/main/bin/python" -B "$G6CODE/memory_probe.py" \
  --layout "$FRESH/server_layout.npz" --kernel "$FRESH/g6_forest.so" \
  --output "$FRESH/memory.json"
```

E1's freeze includes the compiler and Python version strings. The runner preserves the new freeze, checks the scientific fields and ledger, then constructs the E2 input view with the original environment metadata. E3 also writes its study summary into the runtime source copy. The runner retains the archived reference and the current host's `study.json` separately and checks the score and history fingerprints. A different local inference time can coexist with identical scores, decisions, and reference-clock results.

If an input check fails, verify the whole archive digest and exact CSV members first. An E2 NumPy failure usually means the V5 interpreter points to the main environment. For an E3 score or history discrepancy, compare the recorded Python, numerical libraries, single-thread settings, and first failing stage log. coremltools on Linux may emit a message about the macOS-only `libcoremlpython` component. The supplied path reads the protobuf and executes C kernels. Confirm the fixed fixture comparison and stage exit status. Changed clocks or model artifacts constitute a separate experimental condition.

## 10. Reproduction evidence

The first clean raw-archive run on November 26, 2026 completed in about 9 minutes 23 seconds. E1 reproduced the 59,054-row, ten-policy final ledger at SHA-256 `70764d87f9dfe092b2660cc57432a38491b218f329afa907fa38ec5b3b776af5`. E2 matched the 14-field matrix and all 83 compared ledger arrays. E3 retrained the models and reproduced all nine score and decision arrays and the ten-field history digest. The E3 internal study verified 48 policy rows. E4 generated five matching JSONs and reconstructed nine tables. E5 generated seven matching JSONs, checked the E4 routing reference and eleven tables, and reproduced the four matched-date contrasts. A separate new pair of Python environments also reproduced the E1 and E2 fingerprints.

The audited release subsequently ran from both raw archives in newly created environments and an empty work directory. The elapsed times below include per-stage output fingerprinting and exclude environment installation. They describe that host, model set and recorded clock.

| Stage | Audited run time | Output files checked on resume |
|---|---:|---:|
| E1 | 34.73 s | 20 |
| E2 | 67.51 s | 15 |
| E3 | 169.07 s | 18 |
| E4 | 119.07 s | 12 |
| E5 | 275.83 s | 31 |

The audited run took about 11 minutes 7 seconds. Its five E4 JSONs, nine E4 CSVs, seven new E5 JSONs, and eleven E5 CSVs matched the archived versions byte for byte. The independent checks reproduced the ten E1 policy outcomes, all 24 E4 window-policy outcomes, the six main E5 policy comparisons, and the primary delayed-policy intervals from daily aggregates.

The archive also records three integrity tests. Moving the final E1 ledger caused the audited runner to detect the missing file and regenerate its original digest. Changing one E5 aggregate byte also triggered detection. Invalid matched-date inputs with a duplicate date, different fraud counts, or changed published effects were rejected. The checks also rejected Python optimization mode, which would disable their assertions. The evidence files give the original and audited records separately, including compatibility with a first-edition work directory.


### English edition verification

The English edition was checked with another clean E1 through E5 run from both original data archives, using the existing pinned environments and a new empty output directory. The five stages took 45.87, 80.25, 188.22, 135.17, and 282.89 seconds on the reference CPU, totaling 12 minutes 12.4 seconds of stage time. The independent checker reconstructed the E3 review lists from transaction scores and the E5 paired results from dated outputs. Its full numerical output equaled the archived independent audit. All 32 comparisons across E4 and E5 were byte-identical (5 + 9 + 7 + 11). The execution digest was `bf0949f3fb87061e7c19cbcc227f4f13326effc609505a9f035c645d01dd5f11`. The stage results, model and ledger fingerprints, individually verified file hashes, and canonical digest of the independent numerical audit are in `evidence/reproduction/english_release_replay.json`.

For a matching run, use the ledger, score matrix, per-stage aggregates, and row-level comparisons as the acceptance criteria. A different elapsed time is expected on a different host.
