# Future Research Roadmap

Future work is prioritized by how much it would strengthen evidence, not by how many additional model variants it would add.

## P0 — Truly prospective chronological validation

**Goal:** close the largest scientific-validity gap.

Design:
1. acquire genuinely new future data not previously inspected;
2. freeze feature contract, model, calibrator, thresholds, statistics, and monitoring plan before outcomes;
3. prohibit readout-driven tuning;
4. perform one chronological prospective evaluation.

Why it matters: current IEEE-CIS V5–V7 evidence is a controlled public-data reanalysis, not a virgin prospective holdout.

## P1 — Physical iPhone / Neural Engine validation

Measure on an actual target device:
- Core ML prediction parity;
- Neural Engine eligibility/placement where observable;
- cold load;
- warm batch-1 p50/p95/p99 latency;
- memory;
- sustained inference;
- thermal/power behavior;
- compressed-model quality/runtime frontier.

This would extend current GitHub-hosted macOS Apple-Silicon runtime parity into physical-device evidence.

## P2 — Real label-maturity and human-review data

Collect/obtain timestamps for:
- transaction;
- review initiation/completion;
- chargeback or fraud confirmation;
- label maturity.

Study:
- delayed quality monitoring;
- label-backfill bias;
- human review accuracy/capacity;
- queue prioritization;
- time-to-review;
- escalation and feedback loops.

## P3 — Shadow champion/challenger evaluation

On future data only:
- freeze champion and challenger;
- run challenger in shadow mode;
- compare drift, calibration, queue overlap, unique TP/FP/FN, and stability;
- define explicit promote/rollback criteria before outcomes.

## P4 — Adaptive and adversarial fraud robustness

Extend natural-shift reliability to adversarial conditions:
- feature manipulation;
- adversarial missingness;
- distribution-shift attacks;
- poisoning;
- model extraction/exfiltration threat modeling;
- adaptive novelty/risk routing.

## P5 — More realistic federated systems

Add:
- partial participation;
- unequal client sizes;
- dropout/straggler behavior;
- many more rounds;
- communication constraints;
- mathematically valid privacy amplification where mechanism/accountant assumptions match;
- poisoning/Byzantine clients;
- robust aggregation.

Continue to separate FL, DP, and Secure Aggregation guarantees.

## P6 — Real economic utility

Only when defensible cost/loss labels exist, replace dimensionless FP:FN scenarios with explicit cost accounting:

`C = c_FP * FP + c_FN * FN + c_review * N_review + other validated costs`

Do not retrofit monetary meaning onto current `TransactionAmt`.

## P7 — Supply-chain and release maturity

Enhance engineering governance with:
- signed commits/tags/releases;
- SBOM;
- dependency vulnerability scanning;
- artifact provenance/attestation;
- reproducible containers;
- branch protection when plan/support permits;
- long-term artifact retention and public-safe documentation where licensing allows.

## Explicit non-priority

Adding another architecture solely to increase the model count is low value unless it addresses a defined evidence gap. The next strongest contribution should improve prospective validity, physical deployment realism, operational labels/humans, adversarial robustness, or privacy/system realism.
