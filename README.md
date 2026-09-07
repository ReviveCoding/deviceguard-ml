# DeviceGuard-ML

Privacy-Preserving On-Device Transaction Fraud Intelligence under Temporal
Drift, Adaptive Fraud, Delayed Labels, and Resource Constraints.

This independent study executed an Open-Core fraud research program over
public simulator source and controlled synthetic extensions. It used no Apple
data and makes no claim about Apple Pay, Wallet, production systems, or physical
device performance.

## Result

`CORE_FINAL_DECISION = BLOCK_DEPLOYMENT`.

DeviceGuard-Hybrid improved locked controlled novel-fraud capture from 0% for
the XGBoost baseline to 19.9%, and overall fixed-threshold capture from 11.8%
to 28.3%. It failed the independent customer-friction gate: locked legitimate
friction was 3.50% against a frozen 1.10% maximum. Locked AP was 0.1400 versus
0.1420 for XGBoost; the paired day-block difference interval crossed zero.
The correct outcome is therefore to reject promotion and retain XGBoost only as
the offline lifecycle champion pending a new protocol and external validation.

![Release gates](reports/figures/release_gates.png)

## Evidence

- [Final status](FINAL_STATUS.md)
- [Results analysis](RESULTS_ANALYSIS.md)
- [Decision memo](DECISION_MEMO.md)
- [Technical report](reports/TECHNICAL_REPORT.md)
- [Claim ledger](CLAIM_LEDGER.json)
- [Experiment DAG](PLAN.md)
- [Feature contract](FEATURE_CONTRACT.md)
- [Data card](DATA_CARD.md)
- [Core ML handoff](COREML_HANDOFF.md)

The canonical compact warehouse is `evidence/deviceguard.duckdb`. Large raw,
curated, model, and temporary data remain under
`/home/bjw-0/.local/share/deviceguard-ml-runtime`.

## Reproduce

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
export UV_PROJECT_ENVIRONMENT=/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml
uv sync --extra dev --frozen
$UV_PROJECT_ENVIRONMENT/bin/deviceguard qualify
$UV_PROJECT_ENVIRONMENT/bin/deviceguard run --resume
$UV_PROJECT_ENVIRONMENT/bin/deviceguard systems
$UV_PROJECT_ENVIRONMENT/bin/deviceguard deploy
$UV_PROJECT_ENVIRONMENT/bin/deviceguard report
$UV_PROJECT_ENVIRONMENT/bin/pytest --cov=deviceguard --cov-report=term-missing
```

GPU commands need host CUDA access. `run --resume` detects completed canonical
evidence and does not retrain. To execute a new scientific protocol, choose a
new protocol ID and preserve the current freeze/locked artifacts.

## Scope

PyTorch 2.14, XGBoost 3.2, and CatBoost 1.2.10 passed CUDA qualification on one
RTX 4090 Laptop GPU. Polars, DuckDB, Spark local[1/2/4], and Ray Data achieved
score/rank/decision parity on the same machine. Compact MLP and XGBoost models
exported to Core ML structures on Linux. Core ML prediction and physical
Mac/iPhone qualification remain external blockers.
