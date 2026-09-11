# Edge Deployment Report

> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.

## Frozen result

The frozen `compact_mlp_distilled` produced AP 0.1661, ROC-AUC 0.7592, Brier 0.0756, ECE 0.1429, fraud capture 0.0836, and legitimate friction 0.0071.

The student architecture is `[128, 64]` with 10,241 parameters and batch-1 suitability. The deployment promotion used development roles only. The canonical paired distillation AP difference was -0.0008 (95% block interval -0.0044 to 0.0034); therefore no distillation advantage is claimed.
