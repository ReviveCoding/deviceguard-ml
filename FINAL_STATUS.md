# Final Status

Overall state: `CORE_COMPLETE_KAGGLE_EXTENSION_BLOCKED_USER_ACTION`

CORE track: `COMPLETE`

External extension: `BLOCKED_USER_ACTION`

Selected lifecycle champion: `xgboost_cuda`

Rejected challenger: `deviceguard_hybrid`

CORE_FINAL_DECISION: `BLOCK_DEPLOYMENT`

## Experiment matrix

| Experiment | Status | Resolution |
|---|---|---|
| E00 | PASS | WSL/software/CUDA qualification |
| E01 | PASS | pinned source and three simulated streams |
| E02 | PASS | schema, row, time, uniqueness, missingness QA |
| E03 | PASS | desktop study, threat model, privacy/source ledgers |
| E04 | PASS | temporal and label-availability contracts/tests |
| E05 | PASS | EDA and drift atlas |
| E06 | PASS | rules and logistic baselines |
| E07 | PASS | XGBoost CUDA |
| E08 | PASS | two CatBoost GPU replicates |
| E09 | PASS | compact CUDA MLP |
| E10 | PASS | weighting and negative undersampling |
| E11 | PASS | MiniBatchKMeans |
| E12 | PASS | Isolation Forest |
| E13 | PASS | CUDA autoencoder |
| E14 | PASS | compact CUDA GRU |
| E15 | PASS | DeviceGuard-Hybrid fusion |
| E16 | PASS | distillation comparison; small positive result |
| E17 | PASS | none/Platt/isotonic/beta calibration |
| E18 | PASS | controlled prior-shift sensitivity |
| E19 | PASS | frozen friction frontier/policy |
| E20 | PASS | disagreement routing |
| E21 | PASS | known versus controlled novel fraud |
| E22 | PASS | adaptive defensive stress |
| E23 | PASS | 0/1/3/7/14-day semi-synthetic delay |
| E24 | PASS | nine weekly prequential windows and day bootstrap |
| E25 | PASS | FULL/EDGE/MIN privacy tiers |
| E26 | PASS | bounded aggregate Gaussian DP telemetry |
| E27 | PASS | Polars/DuckDB/Spark/Ray parity and local timing |
| E28 | PASS | FP32/FP16/INT8/pruning source-runtime study |
| E29 | PASS | Core ML export, monitoring, retraining, lifecycle, rollback |
| E30-CORE | FAIL | G4 legitimate-friction gate failed; core scientifically closed |
| E30-EXTERNAL | BLOCKED_USER_ACTION | Kaggle credentials/rule acceptance absent |

## Headline supported findings

The locked set has 99,233 simulated transactions and 862 fraud labels. The
challenger produced AP 0.1400, XGBoost 0.1420, with a paired day-block AP
difference of -0.00193 (95% bootstrap interval -0.01589 to 0.01083). At the
frozen threshold, challenger capture was 28.31% and legitimate friction 3.50%.
Controlled novel-family capture was 19.92% versus 0% for XGBoost. The friction
gate required no more than 1.10%, so promotion is blocked.

Negative findings include weak stand-alone anomaly AP, no AP superiority,
large MIN feature loss, FP16 lacking a source-CUDA speed advantage, INT8 AP
loss, and a drift-only retraining trigger that never fired. These results are
retained in canonical evidence.

## Environment and systems

One NVIDIA RTX 4090 Laptop GPU (16,376 MiB, driver 610.62) was observed.
PyTorch CUDA/BF16, XGBoost CUDA hist, and CatBoost GPU smokes passed. All seven
same-machine backend configurations matched 99,233 rows, score rankings,
decisions, and scores within 1.11e-16. This is not multi-node evidence.
Mean daily CP@100 was 0.0602 for DeviceGuard and 0.0325 for XGBoost; the
post-locked TreeSHAP/permutation analysis is associative, not causal.

Core ML structural export passed for the compact MLP ML Program and XGBoost
tree ensemble. Core ML runtime and Apple-device qualification are
`BLOCKED_EXTERNAL`. The generated model hashes are in `COREML_HANDOFF.md`.

## Software qualification

The reproducible environment is locked in `uv.lock`. Final results of format,
lint, typing, tests/coverage, build, and installed-wheel import are recorded in
`artifacts/software_qualification.json`. CPU-safe CI is in
`.github/workflows/ci.yml`; it does not reproduce GPU experiments.

## Exact commands

Open-Core resume:

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml && \
UV_PROJECT_ENVIRONMENT=/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml \
uv run deviceguard run --resume
```

Kaggle extension after authentication and rule acceptance:

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml && \
uv pip install \
--python /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python \
kaggle && \
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/kaggle \
competitions download -c ieee-fraud-detection \
-p /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
```

Mac/iPhone handoff:

```bash
xcodegen generate --spec apps/ios_demo/project.yml --project apps/ios_demo && \
xcodebuild -project apps/ios_demo/DeviceGuardDemo.xcodeproj \
-scheme DeviceGuardDemo -configuration Release \
-destination 'platform=iOS,name=<DEVICE_NAME>' test
```

## Claim limits

All model findings are simulated/offline. The delay study is semi-synthetic.
No stronger Apple, production, physical-device, real-chargeback, external
dataset, or multi-node claims are supported. Resume-safe wording is in
`reports/RESUME_BULLETS.md`; prohibited formulations are in
`CLAIM_BOUNDARIES.md`.
