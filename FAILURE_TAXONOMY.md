# Failure Taxonomy

| ID | Failure | Evidence/control |
|---|---|---|
| F01 | Cold entity | `customer_prior_count == 0` slice; 2.51% locked |
| F02 | New terminal/device proxy | generated terminal novelty; 0.91% locked |
| F03 | Behavior switch | frozen novel E mechanism |
| F04 | New merchant/terminal | terminal novelty monitoring |
| F05 | Amount tail | known B mechanism and amount quantiles |
| F06 | Velocity burst | known C mechanism |
| F07 | Low-and-slow fraud | frozen novel D mechanism |
| F08 | Missing identity/context | corruption taxonomy; source has zero missing values |
| F09 | Delayed label | 0/1/3/7/14-day sensitivity |
| F10 | Novel fraud | known/novel capture table |
| F11 | Prior shift | controlled prior recalibration table |
| F12 | Feature corruption | feature-contract/mutation tests |
| F13 | Model disagreement | selective routing study |
| F14 | Calibration failure | calibration gates and time slices |
| F15 | Core ML conversion/parity | both exports pass; runtime blocked |
| F16 | Runtime regression | source-runtime and backend timing |
| F17 | Drift-trigger failure | drift-only retraining triggered zero times |
| F18 | Rollback failure | injected mismatch rollback passed |

Operationally decisive failure: frozen threshold transfer caused 3.50%
legitimate friction, failing G4. Infrastructure failures were also retained:
the initial Spark path rejected Parquet nanosecond timestamps, Ray exceeded a
Unix-socket path limit, and the raw XGBoost Booster conversion lacked class
labels. Bounded repairs passed without altering scientific choices.
