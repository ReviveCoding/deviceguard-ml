# Core ML-compatible XGBoost candidate

`xgboost_coreml_compat_v7` is separately trained and is not the immutable V6 scientific
XGBoost model. Three configurations were frozen; validation selected trial
3. XGBoost 1.7.6 and
coremltools 8.3.0 produced an official
`ct.converters.xgboost.convert` artifact.

- Source JSON: 4959876 bytes,
  SHA-256 `db5b699519b02c8a2cb148a7a1023e333914a89e87d89185703dbb536c875641`.
- Core ML model: 2724806 bytes, type
  `treeEnsembleClassifier`, specification version
  1, SHA-256
  `6a6c86a5304b893b7140ab7d73c1b72e59478e046d09ff69f15786cf883e0863`.
- Canonical calibrated AP/Brier/ECE: 0.180702 /
  0.033123 / 0.001462.

Static load and feature/output contract checks passed on Linux. Numerical Core ML
prediction remains `BLOCKED_EXTERNAL_MACOS_REQUIRED`.
