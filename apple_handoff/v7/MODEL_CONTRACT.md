# Model contract

The XGBoost candidate accepts 14 scalar float inputs in the exact order recorded in
`COREML_ARTIFACT_MANIFEST.json` and returns label `fraud` plus `classProbability`.
The compact package consumes the immutable V6 14-feature vector contract. Missing values,
categorical encodings, and standardization must match the governed IEEE_EDGE preprocessing.
