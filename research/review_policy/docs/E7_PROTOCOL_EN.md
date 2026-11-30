# G6 DeviceGuard-Review E7 experiment protocol

November 27, 2026

## Decision and scope

Retain the shared 14-field histogram gradient booster with arrival-time policy C as the incumbent. First test whether a different representation of the same transaction attributes brings previously missed frauds into reach. Then test whether one local challenger can change decisions selectively without losing the frauds the incumbent already captures. Calibration, second-model calls, and daily capacity allocation have separate comparisons. E7 is the proposed next study. The measured results in this document are from E1–E6 and their retrospective diagnostics.

| Work package | What changes | Main comparison | When to run |
|---|---|---|---|
| 0. Baseline and timing | Reproducible inputs, eligibility and accounting | Frozen E3/E4/C and E6 receipts | First |
| 1. Local scorer | Nominal representation and missingness | S0, pooled-code control, S1, S2 | First modeling experiment |
| 2. Candidate generation | Which additional transactions qualify for a second look | Fixed-size union against incumbent and equal-cost local specialist | After package 1; a useful nominator can advance even if its stand-alone decisions lose |
| 3. Selective correction | How far to move an incumbent score toward a challenger | Constant mixtures and ungated replacement against change-aware, directional gates | Freeze one local challenger first |
| 4. Persistent bias and operating conditions | Past mature residual or exposure state | One feature family at a time with the same gate | Where the earlier data support it |
| 5. Calibration and resource allocation | Probability map, timing of reviews, allocation of second scores | Change one component with scorer and ex ante resources fixed | On the diagnostic triggers below |
| 6. Server, transfer and confirmation | Timeliness, fallback, external workload, new outcomes | Local-only and equal-call routes; later outcome-linked stream for confirmation | Separate systems and confirmation stages |

## 0. Evidence and executable baseline


| Historical observation | What it changes in E7 |
|---|---|
| E3 found 587 versus 467 frauds in 1,999 retrospective reviews. Its preset local threshold also found 533 in 1,681 reviews versus 467 in 1,999. | Preserve both matched-volume ranking and arrival-time evaluation. |
| Development C reviewed 1,546 of 59,054 arrivals and found 446 of 1,851 frauds. Of 1,405 misses, 1,400 were at or below 1/6 and 874 below 5%. | At fixed scores and floor, perfect allocation can add at most five on this window. Measure how far a new scorer reaches below the old floor. |
| At daily matched volume, the shared list B held 441 frauds. Adding specialist proposals gave 486 frauds in 1,829 candidates. Adding both the specialist and forest gave 555 in 2,929. Only 106 of the 1,400 below-floor misses and six of the 874 below 5% entered that last union. | A candidate pool is a coverage diagnostic. Carry its size, cost and final retention into any improvement claim. |
| E6 fitted 349 encoded coefficients from 151 different-label pairs. Across 3,192 reviews on 118,108 arrivals, C, daily shared ranking and E6 found 971, 962 and 964. E6 admitted 30 and displaced 28 against the daily ranking. | Keep C. Count gains and displacements separately. Use low-dimensional corrections and chronological out-of-fold predictions. |
| On development E6 changed 68 pairs. Ten helped, 14 hurt and 44 tied. With the same band and swap limit, perfect knowledge could have added at most 37 to the shared ranking, or ten by accepting only favorable pairs from E6's fixed list. | Separate proposal quality from the decision to accept a change. Treat both ceilings as hindsight diagnostics. |
| Extra history lost 20 at 590 final slots. The additional address/card feature lost 23 across 1,770 matched slots. Selective 24-field routing found 518–519 versus 523 locally at 1,650 slots. | Keep current fields for the principal comparison. Any stateful feature or server route must earn its incremental cost. |

Start from the published E6 attempt `results/e6/e6-20261127-172149Z-o8glqz79/artifacts/`. Resolve raw data, models, clock and environments through its provenance. Reuse the E4 policy implementation, E3 model/encoder and `experiments/decision_ledger.py`. Reuse the existing independent checker `experiments/verify_e6_ledger.py` with the pinned interpreter and that artifact directory. The regression anchors are the six capture counts in the following table. Also reproduce the 1,400/5 miss partition, all unique arrival IDs and exact calendar caps. The E1 all-call audit anchor is 2,068 false positives among 56,841 labeled negatives including fallback. A failed reproduction is an implementation issue, not a scientific result for an E7 arm.

| Window | Transactions | Reviews per method | C | Daily shared | E6 |
|---|---:|---:|---:|---:|---:|
| Development | 59,054 | 1,546 | 446 | 441 | 437 |
| Historical final | 59,054 | 1,646 | 525 | 521 | 527 |

## Time, populations and what can be claimed

Use the IEEE order by transaction time and ID. Index ranges below are zero-based, stop-exclusive. Raw attributes available at arrival are allowed. Fit category dictionaries, imputers, score cutoffs and normalizers from the designated past. At tied timestamps, read the prior state before inserting the batch. Anonymized card/address groups do not identify unique customers.

| Historical fold | Base fit | Base calibration | Reference/warm-up | Evaluation |
|---|---|---|---|---|
| Early 1 | [0, 88581) | [88581, 118108) | [118108, 177162) | [177162, 236216) |
| Early 2 | [0, 147635) | [147635, 177162) | [177162, 236216) | [236216, 295270) |
| Early 3 | [0, 206689) | [206689, 236216) | [236216, 295270) | [295270, 354324) |
| Late reference | [0, 295270) | [295270, 354324) | Past data before the evaluation, including the published older calibration and policy windows | Dev [472432, 531486); final [531486, 590540) |

**Two runs answer different questions.** The parity run reproduces the exact historical fits, timing and results above. For an as-of comparison, release an arm at the start of the seventh complete calendar day before the first evaluation day. Use the table's base-fit and calibration ranges as upper bounds. Training or calibration rows are usable only if their outcomes were observable by release. With assumed delay L, a row from day j is eligible on day d if j < d − L. Run L = 7 as the primary scenario and L = 30 as a sensitivity analysis. Use observed label timestamps when they exist. If a delayed baseline must be refitted, compare its competitors to that same fold-and-delay baseline; keep its counts separate from historical parity. Log the realized boundaries, counts, initial history and release times.

Warm each arm's own frozen score history before evaluation. Supply the required seven days of prior arrival volumes and three complete days of prior scores. Carry earlier consumption on a partial first day, including the opening state of day 161 between development and final. Freeze one late recipe before development, then replay through final continuously. Outcome labels for scoring are joined after selections are complete.

**Selection schedule.** Generate out-of-time predictions for all preregistered base arms on the three early folds. For choosing the late recipe, use only early-fold dates whose labels are mature at its release. Order unique dates and use the first 40% to shortlist the local challenger, the next 35% to fit a gate, the next 10% for any optional post-gate probability map, and the last 15% for one recipe selection. Split after floor(0.40D), floor(0.75D) and floor(0.85D) distinct dates. Keep the full date on one side of every split. These meta-model inputs are forecasts actually made out of time. Never train a gate on in-sample base scores. If an inner role has too little support to estimate its model, fall back to the pooled or identity rule and report the affected count. Never fill it from dev/final. For rolling early gate evaluations, learn only from already scored, mature earlier folds and mark unavailable folds explicitly. Compare the base arms on all three early folds with eligible training and calibration observations from both classes.

The early folds, the older windows and both late slices have informed previous research. Their measured effects are historical. The official later IEEE stream has 485,866 usable post-warm-up arrivals with no linked outcomes. It supports workload and cap verification. A new chronological outcome-linked population is required for independent performance confirmation.

## Outcomes, resources and advancement

For every arm record arrivals, completed decisions, review count R, labeled frauds P, captured frauds TP, false positives, false negatives, known-negative denominator, and all unresolved or unknown states. For replay with complete binary labels define loss L = FP + 5FN. The primary online benefit is 1,000 × (L_reference − L_candidate) / arrivals, at the same ex ante hard daily cap. Positive benefit favors the candidate. In the retrospective diagnostic use exactly the daily count spent by the reference on that segment, tie-break by smaller transaction ID, and count net captures. The realized daily count is future information for an arrival-time rule.

The daily review cap is rounded half-up from 3.4% of mean arrivals in the preceding seven complete days. C reallocates the remaining capacity hourly using past scores and keeps the 1/6 probability floor. Use the released tie and cutoff implementation. Review capacity, second-model evaluations and server calls are separate units. Charge scores computed even when their proposal is discarded. Report service and delay costs separately from classification loss. For uniform FN weight w and extra cost c per review, the candidate's change is (1+c)ΔR − (1+w)ΔTP. Use the E4 sensitivity grid w ∈ {2,5,10,20} and c ∈ {0,0.1,0.5}; keep w = 5 and c = 0 primary. With 354 additional reviews and 27 additional TP the seven-day local update needs w > 12.11 at c = 0 to save loss. At equal R, E6's observed seven fewer TP cost 42 units at w = 5.

Operational outcomes with unresolved actions or missing outcomes need an explicit accounting bound. For a mature known-negative population of size Nneg with F confirmed flags and U unresolved actions, report F/Nneg through (F+U)/Nneg. Record unobserved labels separately. Never assign zero loss to unknown cases. Expose outcome coverage and compare cohorts before ranking arms; an arm with poorer coverage cannot win by omitting cases. Use predeclared score bands, product groups, missing/unknown codes, time of day and fallback status for diagnostics. Actual monetary recovery and investigator productivity need their own observations.

For ready-to-review candidates use paired daily differences, a circular three-calendar-day block bootstrap, 4,000 draws and seed 731. Aggregate fragments of the same date; do not bridge gaps or unrelated folds in the early analysis. Keep fixed-action uncertainty separate from between-fold refit variability. Report 1- and 7-day block sensitivities and effects per window. Intervals on small folds are descriptive. Use one chosen recipe for the late comparison. Exploratory arm and subgroup intervals inform research prioritization.

**Research decisions.** Select at most one stand-alone candidate and one local nominator in the early screen. Among feasible stand-alone candidates rank positive online benefit first; among nominators use unique frauds outside the baseline per equal extra candidate budget, then cheaper inference as a tie-breaker. If none beats the existing nominator, use the existing local specialist as the controlled gate input. A secondary study can proceed even when stand-alone replacement fails. Keep a historical finalist only when its late pooled online benefit is positive, its primary 95% lower bound exceeds zero, both late point estimates are nonnegative, and cap, timestamp and accounting invariants hold. A conflicting or imprecise effect retains C and is reported as such. This criterion is a proposed research default. Operating adoption additionally needs a prespecified worthwhile effect in actual cost units and confirmation on newly linked outcomes. When labor or service cost is unknown, publish its break-even value.

## 1. Local representation and low-score rescue

Use the same E3 histogram gradient boosting settings and seed 307 for the controlled contrasts. Keep the FIT population, eligible calibration data, 14 raw inputs and C fixed within each comparison. Three numeric inputs are transaction amount, dist1 and dist2. The 11 candidate nominal fields are ProductCD, card1–card6, addr1–addr2 and payer/recipient email domains. Preserve raw missing indicators at ingestion before FIT imputation. A numeric-only export kernel is available for the incumbent; check every new encoding end to end.

| Arm | Definition | Identifies |
|---|---|---|
| S0 | Existing encoder, numeric histogram splits, and historical calibration family | Baseline |
| Pooled ordinal control | Starting from S0's FIT-transformed values, retain the 16 most frequent codes per nominal field. Pool other values. Present the retained codes with their incumbent numeric ordering and one fallback code. Vocab ties use a stable code-order rule. | Effect of losing long-tail detail, when compared with S0 |
| S1 | Identical vocabulary, pooling and S0 missing treatment as the pooled control. Use one membership indicator per retained value and one pooled indicator. Keep numeric fields unchanged. | Nominal membership versus ordered splits at the same vocabulary |
| S2 | S1 plus raw missing flags and per-nominal-field previously unseen flags. Fit the full known-value vocabulary on FIT so a known rare value is distinguishable from an unseen value. Count missing and unseen separately. | Incremental value of missingness or novelty |

Fix 16 retained codes before the run. Refit the ordinal model under three consistent nominal-code permutations as a diagnostic, preserving missing/pooled values. A lookup must use the same permutation in fit, calibration and evaluation. Permutations are not independent datasets. A single CatBoost categorical comparison on the same raw fields is a model-family diagnostic; keep it out of the controlled S0/S1/S2 attribution. If pooling harms rare cases, test predeclared larger coverage or a past-only smoothed category statistic as a separate challenger. Label-informed encodings require mature labels, out-of-time construction and an explicit cold-start value. Any extra historical field moves to the stateful branch with its own availability and compute receipts.

Report how many previously missed label-positive cases below the fixed S0 1/6 floor and below 5% enter the candidate pool and how many reach final review. Show displaced frauds, retained incumbent frauds, review counts, runtime/size and unknown-category behavior. Keep each slice anchored to S0. A rising AP or better Brier score alone cannot advance a representation.

## 2. Candidate generation and two budgets

Use B for the shared daily list, E for the local specialist list, and F for the stored forest list only in the retrospective replay. Reproduce B ∪ E and B ∪ E ∪ F on development. For transactions outside B, specialist-only, forest-only and double nominations contained respectively 35/149, 69/1,100 and 10/134 frauds. An extra vote for agreement has no empirical priority. Never add source-specific gains without subtracting overlap.

Run the following comparisons on earlier dates before freezing a source. At fixed daily review count K, examine at most K additional distinct nominees in the main batch comparison. Replay extra-nominee budgets of floor(K/4), floor(K/2) and K for yield curves. Preserve B in the pool; if K is zero, its diagnostic queue is empty. Order entrants by each source's percentile from past scores and then ID. Compare local specialist nominations, the best local representation from package 1, equal shares across sources, and allocation by earlier unique marginal yield. For an equal-share quota, give the remainder to the cheaper source, deduplicate first, and reassign unused slots in a recorded order. No scored union is an achieved review list.

Two separate limits govern live experiments. A cheap already-computed score can nominate a row. A costly score can only be requested using features available before running it. Begin with the unconstrained local-scoring arm and report its full compute count. In the budgeted sensitivity arm allow at most one additional score per daily review slot of ex ante capacity (also test half that quantity). This is an experimental allocation, not a known operational budget. Compare pre-call rank or disagreement proxies and equal-volume controls with the same allowance. Use past cutoffs instead of realized daily K. Log all arrivals, requests, obtained scores, nominations and review charges. A forest score on every row is an offline coverage/teacher diagnostic unless every inference is paid for. Compare per-source unique yield, overlap, extra scoring cost and final capture.

## 3. Bounded directional correction

Calibrate the incumbent and one fixed local challenger on eligible prior data. At arrival let z0 and z1 be clipped finite log-odds, d = z1 − z0, and z = z0 + a(x,d)d. Choose a in [0,1]. Set the correction to zero when a challenger is unavailable. Maintain the original S0 probability and action in the identity control. The change from ABC BBox is concrete: the correction receives the proposed change itself, its direction and its support.

| Arm | What is fixed or learned |
|---|---|
| Identity, constant mixture, replacement | a = 0, 0.5 or 1. Use the same candidates, endpoint scores and costs. |
| Gate without change information | One low-dimensional logistic gate using baseline margin to the past cutoff, nomination source and missing/unknown indicators. |
| Gate with change information | Add signed difference and its magnitude to the same gate. Report coefficient count. Use a matched-complexity control with shuffled change features within training day as a diagnostic. |
| Directional gate | Share the main slopes; allow the upward and downward changes separate intercepts. Compare to the preceding gate on identical rows. |

Fit to historical out-of-time outcomes by minimizing Bernoulli log loss of the blended score with ridge regularization. Standardize inputs using gate-fit rows only. Use a pooled gate or identity when the two directions lack support. Fix regularization before the historical readout, e.g. ridge weight 0.1 on mean loss and standardized slopes as the initial default. Report distinct dates, transactions, positive labels and informative changes. The primary gate uses the blended score directly. Evaluate reliability near the floor. Any subsequent probability remapping is an isolated package 5 arm and gets its own historical calibration interval.

In the arrival-time comparison apply C to the blended score and its own past reference history. In the end-of-day comparison keep baseline K and test the two-by-two design below under the original floor(K/20) turnover ceiling. The primary question is whether the same slots contain more frauds.

| | Fixed acceptance | Learned selective acceptance |
|---|---|---|
| Original 20% boundary band | Reproduce original E6 pair list and accept the original positively ordered changes | Hold the listed proposal pairs fixed; the gate can only decline exchanges |
| Expanded nominations | Permit challenger-only nominees outside the original band, up to the same number of outside candidates as the original band. Freeze the pairing/order rule and keep the same swap limit. | Use the same expanded pairs and the same learned acceptance rule as in the cell above |

For a reproducible expanded list, rank the union of eligible boundary outsiders and new nominees by challenger-minus-incumbent historical percentile, with challenger percentile then smaller ID breaking ties. Truncate to the original outside-band count. Rank incumbent sellers by ascending archived E6 corrected score; pair buyers and sellers one-to-one. Use the same frozen E6 corrected-score ordering test for fixed acceptance; the selective cell may veto such a pair using the directional gate's incoming-versus-incumbent score comparison. Keep pair generation identical within each row. If the fitted E6 producer is unavailable on an earlier fold, fit its published recipe only from that fold's prior data or mark that comparator unavailable. Report the expansion effect with fixed acceptance, the veto effect on each fixed list, and their interaction. No swap of a previously committed online review is allowed.

## 4. Conditional bias, history and exposure

**Corrosion-derived bias state.** From earlier mature outcomes, compute the signed residual y − predicted probability by source and distance from the cutoff. Start with a small number of groups specified from past data. Use the previous 28 eligible calendar days and shrink the group average toward the pooled mean with 100 pseudo-observations. Compare no offset, pooled delayed offset, and the same gate with or without the lagged group residual and support. First test whether past residual direction predicts the next interval. Use the true observation timestamp if available, and seven- and 30-day as-of versions otherwise. Tie any update to the same scorer/calibration version or predeclare its reset. An unexplained score drift can trigger monitoring; it supplies no label.

**PHT-derived exposure state.** Compare clock-only, raw volume and normalized exposure using the same gate and raw score. Compute cumulative arrivals before t divided by the mean full-day volume on seven earlier complete days, together with excess incumbent above-floor arrivals relative to the same hour on prior complete days. Preserve the raw inputs as controls and use frozen S0 to make the state comparable across policies. Use a cold-start indicator when history is insufficient. Calendar time still determines label maturity. Keep this state only if it adds value over raw volume at matched capacity and improves the arrival-time decision.

**History fallback.** Historical features had opposite effects for complete and missing detailed keys, and a simple missing-key fallback already underperformed the incumbent. Treat an additional relationship feature or stateful specialist as a conditional source. Check its incremental rescue after overlap and its calibration across groups. Log availability before each decision, including same-time insert ordering. Keep the history-free route for absent inputs. Test state costs and fitting window separately.

## 5. Recalibration, allocation and decision costs

Run a recalibration comparison if a scorer improves matched-volume ranking while losing online, or earlier mature observations show a persistent error near the floor. Compare frozen calibration, recent Platt fit, and one shrunk intercept adjustment on identical base scores, mature rows and dates. Measure Brier, error near 1/6, fraction above the floor, ΔR, ΔTP and online loss. Separate ranking from scale using a constant log-odds shift control. Compare fixed A/B/C/D and any adaptive selection using exactly the same warm-up and information. Update only when its isolated benefit survives the intended cost scenario.

For review pacing, first locate older dates where capacity binds using only predecision volume to activate a conditional arm. Use the published post-exhaustion audit as a retrospective stress descriptor. Model the value λ(t,b) of saving the next slot at hour t with b slots left. Estimate it from prior complete day profiles, pooling sparse hours. Spend the available slot when 6p − 1 − c exceeds the estimated value. Compare C, fixed pacing, and historical-yield pacing at the same cap and scores. Keep a nonnegative opportunity cost. Report first exhaustion time, eligible frauds after exhaustion, unused slots, displaced early frauds and actual total loss. Replay all dates and report the cost of unnecessary activation. Fit traffic distributions or sample whole previous days for stress analysis; preserve time dependence. The equal versus unequal second-score quotas in package 2 are the corresponding grid-allocation comparison for computation.

## 6. Routing, external validity and closure

First compute an explicitly optimistic ceiling for server information on the same older rows. An oracle with correct hindsight may choose the better local or server action under ideal delivery; use the same offline review budget for the matched-volume version. If even the relaxed ceiling cannot cover the cost at the tested operating point, close the route there. Otherwise estimate the joint value of an on-time reply and a better final action from pre-call information. Charge attempts including failures. Compare no calls, fixed/equal calls, the previous value selector and the challenger under the published median and stressed service clocks. Respect causal dispatch at midnight and retain the local action after a lost or late response when available. Preserve unresolved actions in denominators and report FPR bounds. The E1 full-denominator reference is 3.638%; the on-time-only 0.642% answers a different question.

For a deployment export, bind encoder, model rounds, calibration and threshold convention. Validate both sides of the decision threshold, including equality, missing values and unknown categories. A 235-round prefix and 275-round export produced 163 different historical server decisions with their own calibration maps. Linux score/decision parity, native runtime parity and physical-device latency are different deliverables. Physical measurements are required for physical-device claims only.

For external e-commerce use its source-specific features and fit. Its previous scorer peaked at 5.72% and the floor selected zero reviews. Track ranking, floor exceedance and coverage before generalizing any policy. On the official later IEEE rows report only workload, drift, completion and cap compliance. For independent confirmation freeze one challenger, its cost assumptions and a worthwhile effect before examining new outcomes. Collect outcome-observation timestamps and the source of feedback. When only selected transactions are adjudicated, document coverage and sampling probabilities; a designed audit sample of passes would require an operational budget. Label-free rows cannot resolve a missed-fraud or recovery claim.

## Decisions after each comparison

| Observed pattern on the earlier comparison | Next design |
|---|---|
| The pooled ordinal control loses to S0 and S1 cannot regain that loss | Diagnose the rare-value groups. Retain original numeric channels in a separate additive arm, or expand the FIT vocabulary once in an earlier fold. Report both compute and low-score reach. |
| Matched-volume rescue and live benefit both improve | Freeze the stand-alone challenger. Any gate must also beat using this challenger directly to justify its added complexity. |
| More true frauds enter an equally sized pool, but fewer survive final selection | Hold that pool fixed and test directional acceptance. If an offline perfect filter has little headroom at the same K, prioritize new input representations instead. |
| Daily ranking improves but online loss rises | Re-evaluate the map and floor with fixed scores and chronological outcomes. Compare changed volume and break-even cost. |
| More reviews and higher capture coexist with higher total loss | Retain the observed trade-off in the cost grid. A different cost objective requires an explicit new decision case. |
| Gains are confined to days with credible pre-arrival capacity stress | Compare conditional activation and all-day activation on every day. Include the cost of false stress alarms. |
| Both candidate and reference miss the same low-score frauds | Report remaining unreachable frauds. Test a genuinely different, available-at-arrival input or local representation before tuning gate complexity. |
| No branch clears the measured historical criteria | Retain C. The study still delivers a falsified improvement hypothesis, operational boundary and reproducible record. |
