# DeviceGuard-ML

[![Ubuntu Core](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/core-ci.yml/badge.svg)](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/core-ci.yml)
[![Windows Portability](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/ci.yml)
[![Fraud review policy](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/review-policy.yml/badge.svg)](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/review-policy.yml)
[![macOS CoreML Runtime](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/coreml-runtime.yml/badge.svg)](https://github.com/ReviveCoding/deviceguard-ml/actions/workflows/coreml-runtime.yml)

DeviceGuard-ML studies how to score and prioritize fraud reviews when labels arrive late, review capacity is limited, and edge models have a restricted feature set. The studies use simulated transactions and historical IEEE-CIS data. Core ML runtime checks use synthetic inputs on hosted Apple Silicon.

## V2 classifier weights

The V2 study retained XGBoost.

[edge-trees.json.gz](https://github.com/ReviveCoding/deviceguard-ml/releases/download/weights-open-core-v2/edge-trees.json.gz) · [XGBoostV2.mlmodel](https://github.com/ReviveCoding/deviceguard-ml/releases/download/weights-open-core-v2/XGBoostV2.mlmodel) · [Inference and evaluation](WEIGHTS.md) · [Release notes and checksums](https://github.com/ReviveCoding/deviceguard-ml/releases/tag/weights-open-core-v2)

## Capacity-constrained transaction review

The latest study compared real-time policies on 118,108 historical IEEE-CIS transactions. The incumbent C detected 971 frauds in 3,192 reviews. A lightweight slot-value policy detected 989 in 3,256 reviews. Its utility gain was 0.373 per 1,000 arrivals, with a 95% paired 3-day interval of [−0.078, +0.861]. Development utility was zero, so the study retained C. Across 137,106 arrivals including warm-up, the lightweight implementation reproduced its reference decisions while saving 894 probability evaluations.

[Study methods, software checks and evidence](research/review_policy/README.md)

## Results by study

| Study | Evidence | Finding |
|---|---|---|
| Open-Core models | Locked simulated transactions | The initial study blocked deployment. The second study retained XGBoost with average precision (AP) 0.1715 and 18.20% fraud capture at its model-specific 1% legitimate-friction target. |
| External model comparison | IEEE-CIS chronological evaluation, full features | XGBoost led under this protocol with AP 0.5798. [Locked results](artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json) |
| Controlled edge comparison | IEEE-CIS temporal reanalysis, restricted features | CatBoost ranked first by AP. The paired interval for its difference from TabPFN-3 included zero. [Evidence index](reports/final/REPORT_EVIDENCE_INDEX.json) |
| Probability calibration | IEEE-CIS temporal reanalysis | The compact model’s expected calibration error fell from 0.142876 to 0.002476. Its AP changed from 0.166082 to 0.152015. [Model results](artifacts/v7/CANONICAL_RESULTS.json) |
| Review allocation | Historical replay with a daily cap and delayed labels | The studies retained policy C. [Results by policy](research/review_policy/README.md) |

Feature sets, time windows and policy thresholds differ across studies. The [comparability matrix](reports/final/REPORT_COMPARABILITY_MATRIX.json) identifies which results share an evaluation protocol.

In the simulated study, the strongest FULL TabM teacher reached AP `0.2181`, but it was not an EDGE
candidate. FT-Transformer improved matched-friction capture but failed the
frozen AP noninferiority gate. DeviceGuard-v2 improved controlled simulated
novel-fraud capture but lost AP and exceeded the artifact-size gate.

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
- [Initial IEEE-CIS access record](reports/v3/IEEE_CIS_EXTERNAL_REPORT.md)
- [Initial TabPFN-3 access record](reports/v3/TABPFN3_REPORT.md)
- [Apple runtime handoff](reports/v3/APPLE_RUNTIME_REPORT.md)
- [Current releases and source downloads](https://github.com/ReviveCoding/deviceguard-ml/releases/latest)
- [Historical and current CI scope](docs/CI.md)

Compact evidence is stored under `evidence/`, `artifacts/` and `research/review_policy/evidence/`. The source distribution includes aggregates and synthetic fixtures. Historical replays also require the separately held inputs described in the [study data manifest](research/review_policy/DATA_MANIFEST.json).

## Reproduce the software checks

From the root of an extracted source archive or Git checkout, follow the [Linux review-policy setup](research/review_policy/README.md#run-the-software-checks). It uses Python 3.11 and a C compiler. It runs with synthetic transactions and includes an E9 dry-run. [GitHub Actions](docs/CI.md) also tests Ubuntu, Windows and the macOS Core ML runtime.

For the earlier Open-Core studies, start in the repository root with the corresponding scientific runtime and its historical inputs available. Set the runtime location for your machine before using the archived resume commands.

~~~bash
export DEVICEGUARD_REPO="$PWD"
export DEVICEGUARD_RUNTIME_ROOT="${DEVICEGUARD_RUNTIME_ROOT:-$HOME/.local/share/deviceguard-ml-runtime}"
export UV_PROJECT_ENVIRONMENT="$DEVICEGUARD_RUNTIME_ROOT/envs/deviceguard-ml"
uv sync --extra dev --frozen
"$UV_PROJECT_ENVIRONMENT/bin/deviceguard" qualify
"$UV_PROJECT_ENVIRONMENT/bin/deviceguard" run --resume
PYTHONPATH=src "$UV_PROJECT_ENVIRONMENT/bin/python" -m deviceguard.v2_pipeline --resume
PYTHONPATH=src "$UV_PROJECT_ENVIRONMENT/bin/python" -m deviceguard.v3_closure --close-partial
~~~

The V1 and V2 resume commands recognize closed canonical evidence. GPU runs require host CUDA access. The [data acquisition notes](DATA_ACQUISITION.md) describe access to external inputs.

### Full evidence on the private runner

The [manual evidence workflow](.github/workflows/full-evidence.yml) runs on the designated Linux runner for `main` and the listed validation tags. It expects `envs/v7_ops_full/bin/python` under `$HOME/.local/share/deviceguard-ml-runtime`. Set `DEVICEGUARD_RUNTIME_ROOT` in the runner environment if the sealed runtime is installed elsewhere. This job produces `ci-results/full-evidence.json` separately from the software checks.

## System qualification

One NVIDIA GeForce RTX 4090 Laptop GPU was physically qualified with CUDA,
PyTorch, XGBoost, and CatBoost. Heavy GPU models ran sequentially. Polars,
DuckDB, Spark, and Ray were used for data/systems work. Software qualification
includes Ruff, strict mypy, pytest, meaningful scoped coverage, package builds,
installed-wheel import, JSON/Parquet validation, and immutable-evidence checks.
