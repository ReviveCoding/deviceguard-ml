# v1 Errata and Clarifications

This document clarifies terminology and comparison scope without modifying the closed v1 protocol, artifacts, thresholds, hypotheses, or decision. The immutable v1 result remains `BLOCK_DEPLOYMENT`.

## Differential privacy terminology

The v1 aggregate telemetry mechanism bounds one high-risk indicator per simulated customer per day. Its privacy unit is therefore **CUSTOMER-DAY CONTRIBUTION-BOUNDED DP TELEMETRY**. It is not an unrestricted whole-user guarantee over the multi-day release horizon. v2 evaluates whole-user contribution bounding and composition separately.

## Policy comparison

The v1 DeviceGuard-Hybrid and XGBoost values at the stored numerical threshold are the actual frozen v1 experiment. That comparison was not matched friction because score scales differed. v2 gives each model its own calibration choice and its own policy thresholds, selected only from authorized calibration and policy roles, at common legitimate-friction targets. All v2 headline capture comparisons use those matched constraints.
