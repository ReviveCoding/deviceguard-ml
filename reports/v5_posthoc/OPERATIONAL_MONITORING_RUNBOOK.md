# Illustrative fraud-model monitoring runbook

**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: `INCONCLUSIVE_EDGE`. Sealed distillation decision: `INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.

Every threshold below is an **ILLUSTRATIVE_OPERATIONAL_GUARDRAIL**, not a validated production threshold. Set production limits prospectively from new operating data, label maturation, capacity, and an approved response plan. Do not change the frozen V5 model or thresholds on this evidence.

| Signal | Window | Baseline | Metric | Warning | Critical | Labels | Owner | Action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input missingness | Hourly/daily | FIT/approved current reference | Per-field missing rate | +2 percentage points | +5 points or schema break | No | Data platform | Inspect upstream schema and backfill; hold invalid batches |
| Unseen categories | Daily | FIT category map | Unseen rate | 2× baseline or +1 point | 4× or +3 points | No | Feature owner | Check encoder fallback and source changes |
| Feature drift | Daily/weekly | FIT when restored; POLICY historical | Categorical JS / numeric PSI | JS ≥0.05 or PSI ≥0.10 | JS ≥0.10 or PSI ≥0.20 | No | ML monitoring | Inspect mix and missingness; open investigation |
| Prediction drift | Daily | Frozen-score baseline | Score PSI / high-risk share | PSI ≥0.10 or +20% high-risk | PSI ≥0.20 or +40% | No | ML monitoring | Correlate with input drift and volume |
| Review volume | Hourly/daily | 890 per 59,054 historical rows | Queue count and rate | +20% vs capacity plan | +40% or queue breach | No | Fraud operations | Staff queue; check false-positive mix |
| Legitimate friction | Matured daily/weekly | 1.038% historical | FP / legitimate rows | >1.25× reference | >1.5× reference | Yes | Fraud policy | Investigate cohorts; do not silently retune |
| Fraud capture | Matured weekly | 13.556% historical | TP / fraud rows | <0.8× reference | <0.6× reference | Yes | Fraud science | Audit missed-fraud mix and label delay |
| Review yield | Matured weekly | 33.71% historical | TP / reviews | <0.8× reference | <0.6× reference | Yes | Fraud operations | Review queue quality and denominator shifts |
| Calibration | Matured monthly | Canonical Brier 0.033084; ECE 0.003647 | Brier / same-estimator ECE | >1.5× reference | >2× reference | Yes | ML validation | Check label maturity and calibration drift |
| Slice degradation | Matured weekly/monthly | Supported frozen cohorts | AP/capture/friction with support | ≥20% adverse shift twice | ≥40% or 3 windows | Yes | ML validation | Investigate ProductCD/amount/time; no slice threshold |
| GPU/runtime health | Before/after each heavy job | 1 GPU, idle; clean Windows baseline | NVML processes, VRAM, Event 13 | Unexpected GPU process | New FECS Event 13 | No | Platform/SRE | Pause heavy jobs; record PID, command, phase, versions |

Apply minimum support (at least 2,000 rows and 50 fraud cases for primary slice alerts), consecutive-window logic, delayed-label backfill, and source-data checks before escalation. An NVIDIA FECS Event 13 is an immediate `BLOCKED_GPU_STABILITY` gate, independent of a process exit code.
