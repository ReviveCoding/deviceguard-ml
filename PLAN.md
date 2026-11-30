# DeviceGuard-ML Execution Plan

Status date: 2026-09-07. This plan implements the [v2.1 research protocol](docs/RESEARCH_PROTOCOL.md). Scientific work uses four lifecycle phases: development,
candidate selection, frozen protocol, and locked evaluation. Locked artifacts
are immutable; an exposed locked result requires a new protocol identity.

## Resource policy

- Physical GPUs: 1 (fresh host inventory; framework qualification pending E00).
- `MAX_HEAVY_GPU_JOBS=1`; GPU jobs are never overlapped.
- Memory-heavy CPU workers: 4 initially, 8 only after memory telemetry.
- Repository holds code and compact evidence. Runtime data, environments,
  caches, checkpoints, and temporary artifacts remain under
  `/home/bjw-0/.local/share/deviceguard-ml-runtime`.

## Experiment dependency DAG

```mermaid
flowchart TD
  E00[E00 environment] --> E01[E01 acquisition/provenance]
  E01 --> E02[E02 data QA]
  E01 --> E03[E03 desktop study]
  E02 --> E04[E04 temporal contracts]
  E03 --> E04
  E04 --> E05[E05 EDA/drift]
  E04 --> E06[E06 rules/logistic]
  E04 --> E07[E07 XGBoost CUDA]
  E04 --> E08[E08 CatBoost GPU]
  E04 --> E09[E09 compact MLP]
  E06 --> E10[E10 imbalance]
  E07 --> E10
  E04 --> E11[E11 clustering]
  E04 --> E12[E12 Isolation Forest]
  E04 --> E13[E13 autoencoder]
  E04 --> E14[E14 temporal model]
  E06 --> E15[E15 DeviceGuard fusion]
  E07 --> E15
  E11 --> E15
  E12 --> E15
  E13 --> E15
  E15 --> E16[E16 distillation]
  E06 --> E17[E17 calibration]
  E07 --> E17
  E15 --> E17
  E17 --> E18[E18 prior shift]
  E17 --> E19[E19 friction policy]
  E19 --> E20[E20 uncertainty routing]
  E04 --> E21[E21 emerging fraud]
  E21 --> E22[E22 adaptive stress]
  E04 --> E23[E23 delayed labels]
  E23 --> E24[E24 prequential]
  E15 --> E25[E25 FULL/EDGE/MIN]
  E01 --> E26[E26 DP telemetry]
  E04 --> E27[E27 backend parity/scale]
  E09 --> E28[E28 compression]
  E15 --> E29[E29 export/lifecycle/monitoring]
  E17 --> E30[E30 locked final]
  E18 --> E30
  E19 --> E30
  E20 --> E30
  E21 --> E30
  E22 --> E30
  E24 --> E30
  E25 --> E30
  E26 --> E30
  E27 --> E30
  E28 --> E30
  E29 --> E30
```

E03 documentation, E26 telemetry implementation, and CPU backend work may run
while one GPU experiment runs. E30 has separate Open-Core and authorized
external-validation layers. Kaggle absence cannot block E30-CORE.

## Execution stages

1. Qualify host, Python environment, CUDA frameworks, storage, and network.
2. Acquire and fingerprint the official Fraud Detection Handbook source;
   generate development, qualification, and sealed final streams from distinct
   seeds using clearly separated base and DeviceGuard extension mechanisms.
3. Validate event/observed/label-available time contracts and past-only feature
   state with mutation tests before any headline model results.
4. Run P0 baseline, anomaly, fusion, calibration, policy, emerging-fraud,
   delay, prequential, privacy-tier, backend-parity, and systems studies.
5. Run feasible P1 GPU/model/compression/DP/lifecycle/Core ML export work.
6. Freeze hypotheses, margins, candidates, data fingerprints, policies, and
   seeds; execute locked evaluation once.
7. Canonicalize raw artifacts, validate claims, generate reports/figures, run
   software qualification, and close every E00-E30 status explicitly.

## Release rule

There is no weighted score. Promotion requires all applicable critical gates
to pass independently. A strong baseline is retained when DeviceGuard does not
justify its added complexity. Missing Kaggle credentials and physical Apple
hardware are reported as external blockers rather than inferred evidence.
