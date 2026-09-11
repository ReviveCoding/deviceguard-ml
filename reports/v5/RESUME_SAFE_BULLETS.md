# DeviceGuard-ML V5 Resume-Safe Bullets

- Recovered and completed the existing r2 protocol without restarting or retraining
  nine valid model artifacts; all data, model, freeze, and checkpoint hashes passed.
- Ran the sole missing TabPFN-3 development inference on one RTX 4090 Laptop GPU,
  then froze policies and candidates before the one-shot temporal readout.
- Evaluated seven 14-feature IEEE_EDGE models with 1,000 paired resamples of 24
  contiguous time blocks; CatBoost ranked first by AP (0.1913), but its advantage over
  TabPFN-3 was inconclusive (95% CI -0.0040 to 0.0252).
- Found no statistically resolved benefit from controlled TabM-mini distillation
  (AP difference 0.0011; 95% CI -0.0012 to 0.0034).
- Qualified GPU/resource and calibration evidence while explicitly excluding Apple
  runtime, production impact, causal feature effects, and commercial TabPFN deployment
  claims.

Use these only with the qualification that LOCKED_FUTURE_V5 is a prespecified public
IEEE-CIS temporal reanalysis historically exposed by V4, not a virgin holdout.
