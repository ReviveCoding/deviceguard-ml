# DeviceGuard-ML

[![Ubuntu Core](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/core-ci.yml/badge.svg)](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/core-ci.yml)
[![Windows Portability](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/ci.yml)
[![macOS CoreML Runtime](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/coreml-runtime.yml/badge.svg)](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/coreml-runtime.yml)

DeviceGuard-ML is an independent fraud-model research portfolio for temporal
shift, delayed labels, privacy-minimized transaction-time features, calibrated
review policies, and edge-resource constraints. It uses public simulator source
and controlled synthetic extensions. It contains no Apple proprietary data and
makes no Apple Pay, Wallet, production-impact, or physical-device claim.

## Capacity-constrained transaction review

The latest review-policy study compares real-time decisions on 118,108 historical IEEE-CIS transactions. The incumbent detected 971 frauds in 3,192 reviews. A slot-value policy detected nine more frauds in 31 additional reviews. Its weighted loss improvement was 0.195 per 1,000 arrivals with a 95% paired 3-day interval of [−0.161, +0.693]. The study retained the incumbent. The E8 and E9 comparisons use the same historical periods.

[Study methods, software checks and evidence](research/review_policy/README.md)

## Current outcome

The repository separates canonical scientific evidence, the V7 operational deep-dive,
repository-contained GitHub hosted CI, a synthetic macOS Core ML runtime smoke check,
and the private manual self-hosted full-evidence gate. CI changes do not alter scientific
results or regenerate predictions. See [CI documentation](docs/CI.md).

| Generation | Evidence | Decision |
|---|---|---|
| V1 Open-Core | Simulated, locked | `BLOCK_DEPLOYMENT` |
| V2 advanced Open-Core | Simulated, locked | `RETAIN_XGBOOST` |
| V2 paired distillation supplement | Simulated, frozen secondary study | Distillation improved student AP |
| V3 IEEE-CIS | Public external benchmark | `BLOCKED_USER_ACTION` before data access |
| V3 TabPFN-3 | Licensed foundation-model baseline | `BLOCKED_USER_ACTION` before weight access |
| Core ML runtime | GitHub-hosted macOS Apple Silicon synthetic parity fixture | CI-gated |
| Physical iPhone / Neural Engine | Physical-device evidence | `BLOCKED_EXTERNAL` |

The best current portfolio model is XGBoost under the V2 simulated protocol:
AP `0.1715` and locked fraud capture `18.20%` at its model-specific 1% policy
threshold. This is not a deployment approval or external-validation result.

The strongest FULL TabM teacher reached AP `0.2181`, but it was not an EDGE
candidate. FT-Transformer improved matched-friction capture but failed the
frozen AP noninferiority gate. DeviceGuard-v2 improved controlled simulated
novel-fraud capture but lost AP and exceeded the artifact-size gate. Negative
results are preserved rather than optimized away.

## Architecture and evaluation

```mermaid
flowchart LR
    A[Transaction-time EDGE features] --> B[Model-specific raw score]
    B --> C[Model-specific calibrator]
    C --> D[Model-specific friction threshold]
    D --> E[Review or allow]
    F[FIT / VALIDATION] --> B
    G[CALIBRATION] --> C
    H[POLICY] --> D
    I[CANDIDATE_SELECTION] --> J[Freeze]
    J --> K[LOCKED_FUTURE]
```

The reproducible diagram source is
[`reports/v3/architecture.mmd`](reports/v3/architecture.mmd). Every serious
model receives its own calibrator and thresholds at 0.1%, 0.25%, 0.5%, 1%, and
2% legitimate friction. Thresholds are selected only from POLICY data; locked
evaluation uses chronological future data and paired temporal resampling.

The executed model ladder includes rules, logistic regression, CUDA XGBoost,
GPU CatBoost, compact MLP and GRU models, TabM, TabM-mini, FT-Transformer, an
official TabR retrieval teacher, compact temporal GraphSAGE, and
DeviceGuard-v2 ablations. A frozen same-seed supplement measured a distilled
EDGE TabM-mini AP difference of `+0.0244`, 95% CI `[+0.0147, +0.0307]`.

## Privacy and deployment boundaries

EDGE students receive no privileged FULL feature at inference. Aggregate
telemetry experiments distinguish customer-day contribution-bounded DP from a
separate clipped whole-simulated-customer horizon accounting experiment; they
do not claim unrestricted user-level privacy.

The selected XGBoost structure was exported to
`artifacts/v2/coreml/XGBoostV2.mlmodel`. Conversion passed on Linux. Core ML
execution is checked on GitHub-hosted macOS Apple Silicon using synthetic inputs.
Physical iPhone execution, Neural Engine placement/benchmarking, runtime memory,
thermal/power, Apple Pay production behavior, and device latency remain unmeasured.

## Evidence and reports

- [V1 final status](FINAL_STATUS.md)
- [V2 final status](FINAL_STATUS_V2.md)
- [V3 final status](FINAL_STATUS_V3.md)
- [V2 matched-friction report](reports/v2/MATCHED_FRICTION_REPORT.md)
- [V2 distillation report](reports/v2/DISTILLATION_REPORT.md)
- [V3 portfolio decision](reports/v3/FINAL_PORTFOLIO_DECISION.md)
- [V3 claim ledger](evidence/v3/CLAIM_LEDGER_V3.json)
- [IEEE-CIS blocker and handoff](reports/v3/IEEE_CIS_EXTERNAL_REPORT.md)
- [TabPFN-3 blocker and handoff](reports/v3/TABPFN3_REPORT.md)
- [Apple runtime handoff](reports/v3/APPLE_RUNTIME_REPORT.md)
- [Git/GitHub publication handoff](reports/v3/GIT_PUBLICATION_HANDOFF.md)

Compact canonical evidence is stored under `evidence/`. Large raw/curated data,
model caches, virtual environments, and temporary scientific data remain under
`/home/bjw-0/.local/share/deviceguard-ml-runtime` and are excluded from Git.

## Reproduce completed evidence

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
export UV_PROJECT_ENVIRONMENT=/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml
uv sync --extra dev --frozen
$UV_PROJECT_ENVIRONMENT/bin/deviceguard qualify
$UV_PROJECT_ENVIRONMENT/bin/deviceguard run --resume
PYTHONPATH=src $UV_PROJECT_ENVIRONMENT/bin/python -m deviceguard.v2_pipeline --resume
PYTHONPATH=src $UV_PROJECT_ENVIRONMENT/bin/python -m deviceguard.v3_closure --close-partial
$UV_PROJECT_ENVIRONMENT/bin/pytest
```

GPU commands require host CUDA access. V1 and V2 resume commands detect closed
canonical evidence and do not retrain locked experiments. External resumption
commands are recorded in the corresponding v3 reports and must only be used
after explicit competition/license authorization.

## System qualification

One NVIDIA GeForce RTX 4090 Laptop GPU was physically qualified with CUDA,
PyTorch, XGBoost, and CatBoost. Heavy GPU models ran sequentially. Polars,
DuckDB, Spark, and Ray were used for data/systems work. Software qualification
includes Ruff, strict mypy, pytest, meaningful scoped coverage, package builds,
installed-wheel import, JSON/Parquet validation, and immutable-evidence checks.
