# Resume Bullets — Final Safe Version

- Built a GPU-qualified temporal fraud research stack spanning XGBoost,
  CatBoost, TabM, TabM-mini, FT-Transformer, retrieval, graph, calibration, and
  Core ML structural export, with model-specific thresholds at matched review
  friction and immutable locked evaluation.
- Retained XGBoost after frozen simulated testing: AP `0.1715` and `18.20%`
  fraud capture at its model-specific 1% friction policy; rejected more complex
  challengers when AP, calibration, or resource gates did not justify them.
- Demonstrated a `+0.0244` AP improvement (95% CI `+0.0147` to `+0.0307`) from
  same-seed teacher/student distillation into an EDGE-only TabM-mini student;
  explicitly separated simulated evidence from blocked public-data and Apple
  device validation.

These bullets make no Apple production-impact, IEEE-CIS, Core ML runtime, or
physical-device latency claim.
