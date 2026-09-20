# V5 posthoc gap audit

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

Sealed tag `v5-edge-controlled-external-validated` at `be7e28c1cf69058e4235e655ec1d74206e9401cb`; operational tag `v5-operational-diagnostics-validated` at `400d1c42371083880ec6c3ba7400cae2ac4130e4`. All 90 files in the existing posthoc manifest hash-match. The current runtime has 0/65 sealed runtime files. No Git-LFS filter is configured and no `.npy`/`.npz` arrays are tracked. Coded FP/FN case tables contain only selected error rows; they cannot recreate full predictions.

| Analysis | Already exists | Complete for request | Scientifically valid | Missing inputs | Action |
| --- | --- | --- | --- | --- | --- |
| Exact canonical table and prose | No | Now complete | Yes | None | Use new JSON and audit |
| Existing posthoc integrity | Yes | Complete at tag | Yes, historical | Runtime for live recheck | Reuse 90 hash-verified files |
| Temporal windows | 8 canonical windows | 10 requested blocked | 8-window diagnostic valid | Aligned scores, labels, TransactionDT | Keep 8-window report; do not relabel |
| FIT-derived amount P50/P90/P99 | POLICY bins | Requested bins blocked | Old bins valid for old protocol | FIT amounts and locked rows | Keep old amount report, mark distinction |
| Product/card/email slices | Yes | Partial | Old definitions valid | Full rows for FIT-only definitions | Reuse supported old slices |
| Missingness 0/1/2/3+ | 1-2/3-5/6+ | Requested bins blocked | Old bins valid | EDGE raw missingness | Do not infer finer bins |
| Category novelty count | Unseen-category rate | Blocked | Rate valid | FIT categories and locked rows | Retain drift rate only |
| Numeric OOD bands | No | Blocked | No result | FIT distributions and locked rows | Future diagnostic only |
| Predefined intersections | Several | Partial | Old intersections valid | New bins and rows | Apply strict support to old tables only |
| Frozen-budget slice policy | Global five budgets; slice 1% | Other slice budgets blocked | Existing global and 1% valid | Aligned scores/labels | Report global budgets and 1% hotspots |
| Amount-weighted capture | Yes | Global 1% now reconciled | Yes, TransactionAmt only | None for old bins | Report count and amount separately |
| Error decomposition/Pareto | Coded FP/FN | Aggregate now complete | Yes, descriptive | Full rows for feature distributions | Report ProductCD shares |
| Model disagreement | Frozen-decision cohorts/overlap | Absolute tails blocked | Existing cohorts valid | All aligned calibrated scores | No ensemble |
| Calibration by slice | Overall, time, amount, missingness, ProductCD | OOD/card/high tail blocked | Old 10-bin estimator valid | Scores, labels, OOD bands | Do not substitute for canonical ECE |
| FIT-reference drift | POLICY-reference drift | FIT reference blocked | Old drift valid | FIT feature rows | Label reference explicitly |
| Error tree/FDR | No | Blocked | No discovery claim | All labeled rows/features | Future exploratory analysis |
| Uncertainty | 24-block intervals for temporal AP/capture | Other metrics blocked | Existing intervals valid | Aligned rows/TransactionDT | No tiny-slice ranking |
| Worst-slice dashboard | Partial | Now complete for old slices | Descriptive, overlapping slices | None for old definitions | Use strict 2000/50 support |
| Monitoring runbook | Alert taxonomy/spec | Now expanded | Illustrative only | Prospective production baselines | Assign windows, owners, actions |
| Legacy JSON interoperability | Slice definitions use Infinity tokens | Strict JSON blocked in old artifact | Python-era evidence remains hash-valid | No missing scientific input | Preserve old tag; use strict JSON for new package |

The repository Parquet artifacts are available and hash-verified, but the historical posthoc canonical runtime recheck cannot be repeated here. Two repository files in that historical manifest (`.gitattributes`, `uv.lock`) changed in later versions; their bytes at the sealed tag match the historical hashes. New row-level requests are `BLOCKED_MISSING_ROW_LEVEL_EVIDENCE`. No prediction regeneration or training was performed.

The existing `artifacts/v5_posthoc/SLICE_DEFINITIONS.json` uses nonstandard `Infinity`/`-Infinity` tokens. It remains hash-valid historical evidence, but fails strict JSON parsing. All newly created JSON artifacts use strict finite serialization.

## Offline verification

```bash
uv run --no-project --with duckdb python scripts/v5_posthoc_slicing_audit.py --verify
uv run --no-project --with duckdb python scripts/v5_posthoc_slicing_reports.py --verify
uv run --no-project --with matplotlib python scripts/v5_posthoc_slicing_figures.py --verify
```

These read the sealed Git blobs and validated aggregate Parquet files; they do not load a model.
