# DeviceGuard-ML V5 Controlled Edge Evaluation

## Decision

V5 completed the existing successor protocol
`deviceguard-v5-edge-controlled-external-20260907-r2`; it was recovered, not
restarted. CatBoost ranked first by locked average precision, but the prespecified
leader-versus-runner-up interval crossed zero. The protocol decision is therefore
`INCONCLUSIVE_EDGE`, not a superiority claim. The controlled distillation result is
also `INCONCLUSIVE_DISTILLATION`.

The canonical numerical artifact is
`artifacts/v5/CONTROLLED_EDGE_RESULTS.json`, bound to successor Freeze B SHA-256
`fe42fb94fad93c93fe8c24e41ce829d30a7ec605469f9b358c833e3ccf697a94`.

## Recovery and evidence boundaries

The authoritative power-loss audit identified `distillation_development` as the last
valid complete phase. Nine surviving r2 model artifacts were hash-verified and
fresh-process deserialized; none was retrained. Only missing TabPFN-3 development
inference was run before new policy qualification, candidate selection, and Freeze B.

`artifacts/v5/attempt1_alignment_defect` remains
`INVALID_PROTOCOL_EVIDENCE_NO_CLAIMS`. Quarantined stale root artifacts remain
`HISTORICAL_ONLY_NOT_CURRENT_V5_EVIDENCE`; no attempt1 outcome informed r2.

`LOCKED_FUTURE_V5` was protected from r2 development choices until the new Freeze B.
It was historically exposed by V4, however, so this is a prespecified temporal
reanalysis of public IEEE-CIS data—not a previously unseen virgin holdout.

## Environment qualification

The recovered environment passed with one NVIDIA GeForce RTX 4090 Laptop GPU and
driver 616.92. PyTorch 2.14.0+cu130 reported CUDA and BF16 support; XGBoost 3.2.0 and
CatBoost 1.2.10 passed CUDA/GPU smoke tests. TabPFN 8.5.0 authorization, weight-license
acceptance, and checkpoint SHA-256
`d0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988`
were revalidated. See `artifacts/v5/ENVIRONMENT_REQUALIFICATION_616_92.json`.

## Frozen design

All controlled models used the same 14-feature `IEEE_EDGE` contract. The temporal
roles contained 295,270 FIT rows and 59,054 rows each for VALIDATION, CALIBRATION,
POLICY, CANDIDATE_SELECTION, and LOCKED_FUTURE_V5. Calibration was model-specific;
thresholds were chosen on POLICY for the frozen friction budgets. The final comparison
used a one-shot locked readout, eight terminal time slices, and 1,000 paired resamples
of 24 contiguous TransactionDT blocks.

## Locked results

| Rank | Model | Calibrator | AP | Recall at 1% FPR | Fraud capture at policy's 1% friction point | Observed legitimate friction | Brier | ECE |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | catboost_edge | platt | 0.191319 | 0.130140 | 0.135563 | 0.010380 | 0.033084 | 0.003647 |
| 2 | tabpfn3_edge | beta | 0.180937 | 0.125621 | 0.118843 | 0.009289 | 0.033329 | 0.002436 |
| 3 | tabm_mini_edge | beta | 0.175591 | 0.119747 | 0.107998 | 0.008814 | 0.033347 | 0.004675 |
| 4 | tabm_edge | beta | 0.173591 | 0.116132 | 0.102576 | 0.008269 | 0.033415 | 0.004974 |
| 5 | xgboost_edge | platt | 0.172421 | 0.121103 | 0.123814 | 0.010204 | 0.033505 | 0.002763 |
| 6 | ft_transformer_edge | beta | 0.168560 | 0.119747 | 0.128333 | 0.010186 | 0.033463 | 0.003706 |
| 7 | logistic_edge | beta | 0.120487 | 0.061455 | 0.050610 | 0.009078 | 0.034507 | 0.005712 |

CatBoost minus TabPFN-3 AP was 0.010382 with 95% paired interval
[-0.003963, 0.025244]. Because the interval includes zero, the ranking does not support
CatBoost superiority. CatBoost terminal-slice AP ranged from 0.127848 to 0.275018,
showing substantial temporal heterogeneity.

TabPFN-3 minus XGBoost AP was 0.008516 with 95% interval
[-0.007627, 0.022664]. Its capture difference at the frozen 1% friction policies was
-0.004971 with interval [-0.022582, 0.012183]. These results do not resolve a
foundation-model advantage. TabPFN-3 remains a non-commercial external baseline.

## Distillation

The students shared architecture, initialization, FIT rows, shuffle/seed contract,
steps, optimizer, and temperature; teacher soft-target loss was the sole intended
difference. Distilled AP was 0.171816 versus 0.170727 plain. The AP difference was
0.001089 with 95% interval [-0.001217, 0.003420]. Capture and recall differences also
crossed zero, so no positive distillation claim is supported.

## Resource interpretation

Development measurements are recorded in
`artifacts/v5/MODEL_RESOURCES_DEVELOPMENT.json`; frozen locked raw-inference timings
are in the two locked-prediction artifacts. TabPFN-3 development fit/cache took
1,302.37 seconds and inference of 177,162 rows took 720.86 seconds, with 10.40 GB peak
allocated VRAM. Its one-shot locked inference took 232.53 seconds for 59,054 rows with
10.22 GB peak allocated VRAM. These are WSL/GPU experiment measurements, not physical
Apple-device or production latency measurements.

## External reference and claim limits

The immutable V4 IEEE_FULL XGBoost AP (0.579795) comes from a different protocol and
cohort. Its descriptive AP gap versus the V5 edge leader is 0.388476, but it is not
part of the controlled V5 ranking and cannot support a causal feature-ablation claim.

Apple runtime remains `BLOCKED_EXTERNAL`. V5 makes no claim about Apple proprietary
data, Apple internal fraud systems, Apple Pay/Wallet production impact, physical
Apple-device latency, Core ML execution, formal user-level DP, causal effects, or
model superiority not supported by the frozen uncertainty rule.
