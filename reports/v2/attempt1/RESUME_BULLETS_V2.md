# Resume Bullets v2

- Built and GPU-benchmarked XGBoost, CatBoost, TabM, TabM-mini, FT-Transformer, compact neural, graph, anomaly-fusion, and teacher/student models on new temporally locked simulated fraud streams with model-specific calibration and matched 1% friction policies.
- Implemented leakage-safe temporal features, per-model calibration and threshold bundles, controlled-novel evaluation, day-block bootstrap inference, and customer-day plus seven-day-clipped whole-user aggregate DP accounting; selected `xgboost` under independent release gates.
- Preserved a negative v1 deployment decision, isolated v2 evidence in a new protocol, and produced reproducible CUDA artifacts, resource Pareto analyses, tests, and resumable external-validation handoffs without claiming production or Apple-device impact.
