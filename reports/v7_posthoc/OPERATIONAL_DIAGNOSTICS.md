# V7 operational diagnostics

All results are `DESCRIPTIVE_POSTHOC`; privacy/SecAgg scenarios are
`OPERATIONAL_WHAT_IF`. No model was retrained, recalibrated, or rescored.

- Supported calibration slices: 36 of 36 model-slices.
- Pearson/Spearman score correlation: 0.757824 /
  0.637050.
- Decision overlap: 254; compact-only:
  435; XGBoost-only: 303.
- Privacy frontier and matched SecAgg wall overhead are copied byte-semantically from
  canonical evidence; no new privacy selection is made.
- External diagnostics remain separate `EXTERNAL_PUBLIC_METHOD_VALIDATION` evidence.
