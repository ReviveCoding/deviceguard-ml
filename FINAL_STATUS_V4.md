# DeviceGuard-ML v4 Final Status

- v1 decision: `BLOCK_DEPLOYMENT` (`v1-open-core-locked`).
- v2 decision: `RETAIN_XGBOOST` (`v2-advanced-locked`).
- v3 decision: `BLOCK_EXTERNAL` (`v3-external-closure-partial`).
- v4 external decision: `CONFIRM_XGBOOST`.
- Best external model: `B2_XGBOOST_CUDA_IEEE_FULL`.
- Best edge model: `M8_FT_TRANSFORMER_IEEE_EDGE`.
- IEEE-CIS: AP 0.5798; Recall@1%FPR 0.5152; capture 0.5282 at 1.1281% observed legitimate friction.
- TabPFN-3: `BLOCKED_EXTERNAL_LICENSE_ACCEPTANCE`; no checkpoint, prediction, or metric.
- Core ML: existing structural evidence preserved; no v4 conversion required.
- Apple runtime: `BLOCKED_EXTERNAL`.
- Software: `PASS` (format, lint, mypy, 50 tests, 100% scoped governance
  branch coverage, build, installed-wheel import, JSON, Parquet, freeze, claim,
  and immutability validation).
- Git: local closure on `v4-authorized-external`; tag
  `v4-authorized-external-validated` is created after this status is committed.
- GitHub push: `BLOCKED_USER_ACTION` (no origin).

This status makes no Apple-data, production-impact, physical-device-latency,
or IEEE-CIS privacy claim.
