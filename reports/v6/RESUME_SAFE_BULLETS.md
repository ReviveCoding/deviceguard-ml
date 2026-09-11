# Resume-Safe Bullets

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

- Canonical class: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`.
- Deployment: `compact_mlp_distilled`, AP 0.1661, Brier 0.0756, ECE 0.1429.
- Distillation: `INCONCLUSIVE_DISTILLATION`.
- Novelty: 21 recovered at 0.005 incremental budget; 274 additional legitimate reviews.
- Host: CPU p50 0.0205 ms; CUDA-host p50 0.1642 ms; never Apple runtime.
- FL: 20 `SYNTHETIC_CLIENT_PARTITIONS`; IID AP 0.1500; non-IID AP 0.1120.
- DP: no formal epsilon; delta 1e-5 is target-only.
- SecAgg+: `BLOCKED_SOFTWARE_DEPENDENCY`.
- Core ML: 9 static artifacts; runtime blocked on Linux.
- Do not push; canonical post-hoc diagnostics begin only after the canonical tag verifies.
