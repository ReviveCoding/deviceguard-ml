# Representative Model Card Plan

The final report should include compact model cards for three representative models rather than one card per historical model.

## Model Card A — V5 CatBoost controlled-edge leader

**Role:** strongest V5 point estimate under the fixed 14-feature IEEE_EDGE contract.

**Evidence status:** canonical V5 public-data reanalysis.

**Required fields:**
- model family and version;
- 14-feature EDGE contract;
- calibrator and policy definition;
- AP, ROC-AUC, Brier, ECE, capture/friction;
- paired uncertainty versus runner-up;
- temporal heterogeneity;
- known weak/error slices from post-hoc diagnostics;
- intended research use;
- prohibited superiority/production claims.

**Critical wording:** CatBoost point rank 1 does not imply established superiority because the paired leader-vs-runner-up interval crosses zero.

## Model Card B — V7 calibrated compact model

**Role:** compact deployment-oriented neural candidate with calibration closure.

**Evidence status:** canonical V7 prespecified public-data reanalysis.

**Required fields:**
- parameter count / artifact footprint;
- source architecture and relationship to V6 raw compact model;
- isotonic calibration selected only on CALIBRATION;
- frozen policy threshold selected only on POLICY;
- Brier/ECE/slope/intercept before and after calibration;
- AP change and tie/ranking caveat;
- Core ML/static portability context if applicable;
- calibration-by-slice limitations;
- no physical-device claim.

## Model Card C — V7 portable XGBoost / Core ML candidate

**Role:** separately trained converter-compatible deployment candidate.

**Evidence status:** canonical V7; not byte-identical to V6 scientific XGBoost.

**Required fields:**
- XGBoost/coremltools versions;
- source JSON and Core ML artifact hashes/sizes;
- canonical AP/Brier/ECE and policy metrics;
- feature contract;
- Linux static-conversion validation;
- later GitHub-hosted macOS Apple-Silicon MLModel.predict parity result;
- 32 deterministic synthetic CI rows and max absolute error;
- physical iPhone/Neural Engine/latency/memory/thermal/power still unvalidated;
- known post-hoc FP/FN and temporal regimes.

## Common model-card sections

1. Model details
2. Intended use
3. Out-of-scope / prohibited use
4. Training/evaluation data context
5. Feature contract
6. Calibration and operating policy
7. Canonical performance
8. Uncertainty
9. Operational diagnostics
10. Resource/deployment status
11. Privacy status
12. Ethical/responsible-use considerations
13. Known limitations
14. Evidence/tag/hash references
