# DeviceGuard-ML V5 Final Status

- Protocol: `deviceguard-v5-edge-controlled-external-20260907-r2`.
- Recovery: continued from the audited frontier; V5 was not restarted and valid r2
  models were not retrained.
- Attempt1: `INVALID_PROTOCOL_EVIDENCE_NO_CLAIMS`; quarantined stale artifacts are
  `HISTORICAL_ONLY_NOT_CURRENT_V5_EVIDENCE`.
- New successor Freeze B SHA-256:
  `fe42fb94fad93c93fe8c24e41ce829d30a7ec605469f9b358c833e3ccf697a94`.
- Locked decision: `INCONCLUSIVE_EDGE`; CatBoost ranked first by AP (0.191319),
  but its paired 95% interval versus TabPFN-3 crossed zero.
- Distillation: `INCONCLUSIVE_DISTILLATION`.
- Software: `PASS` (54 tests; Ruff format/check; strict mypy over 40 source
  files; sdist/wheel build; fresh installed-wheel import; final artifact verifier).
- Apple runtime: `BLOCKED_EXTERNAL`.
- TabPFN-3: qualified non-commercial external baseline; no commercial deployment
  claim.
- Git: commit and immutable tag are created only after this status and the final
  evidence manifest pass.
- Push: not authorized.

`LOCKED_FUTURE_V5` is a prespecified temporal reanalysis historically exposed by V4,
not a previously unseen virgin holdout. This status makes no Apple-data,
production-impact, physical-device-latency, Core ML runtime, causal, or unsupported
superiority claim.
- Locked decision: `INCONCLUSIVE_EDGE`; CatBoost ranked first (AP 0.191319), but its
  AP difference versus TabPFN-3 had 95% CI [-0.003963, 0.025244].
- Distillation: `INCONCLUSIVE_DISTILLATION`.
- Evidence class: prespecified public IEEE-CIS temporal reanalysis historically
  exposed by V4, not a previously unseen virgin holdout.
- Apple runtime: `BLOCKED_EXTERNAL`.
- TabPFN-3: non-commercial foundation-model baseline; no commercial deployment claim.
- Software and evidence gates: `PENDING_FINAL_QUALITY_GATES`.
- Git commit and immutable tag: pending final gates.
- Push: not authorized.

No Apple proprietary-data, internal-architecture, production-impact, physical-device
latency, Core ML runtime, causal, unsupported superiority, or formal user-level DP
claim is made.
