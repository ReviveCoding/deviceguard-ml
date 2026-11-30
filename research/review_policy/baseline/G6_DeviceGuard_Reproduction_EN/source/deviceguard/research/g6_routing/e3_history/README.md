# G6 E3 transaction history and call value

This study reuses the frozen G6 IEEE-CIS matrix, E2 optional-call rule and per-transaction fault stream. The aggregate record is in evidence.json. Individual transactions, model weight files and prediction ledgers stay in the local experiment runtime.

## Reproduce

Use the E1 Python environment and its verified e1_confirm directory with the labeled CSV, arrays and frozen E1 artifacts. From this directory run the following commands in order. The scripts accept --source and --out. One CPU thread and the existing C compiler are sufficient.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
    python fit_models.py
    python evaluate.py
    python controls.py
    python equal_calls.py
    python operating_points.py
    python verify_study.py

The default source and runtime output are under ~/.local/share/deviceguard-g6. A cached history matrix is bound to the labeled CSV hash and feature extractor. To repeat the timing measurement, select a fresh output directory. Milliseconds depend on the host. The saved aggregate includes the exact timing values of this run.

## Study design

Two matched histogram boosting servers use the same examples, tree settings and calibration protocol. Separate heads handle transactions the fixed edge flags or allows. The second server also uses prior 1-day and 7-day counts, elapsed time and log-amount deviations. Event-time ties are read together before any updates. The two card-based grouping keys use original missing values and are transaction proxies.

The chronological roles are FIT for the models, VALIDATION for calibration, CALIBRATION for conditional call value, POLICY for call thresholds and a later development period for matching review load. The last labeled period is a previously inspected historical evaluation. The inherited edge cutoff was fixed in the preceding G6 analysis.

The main evaluation compares both servers on the same old schedule and on two learned schedules. It includes fixed decisions, thresholds matched to development review volume, and a retrospective exact-size review queue. A periodic-block control places exactly 4,724 calls per policy and period. A resident 14-input implementation, single-model controls, individual feature families and delayed call-only history are also evaluated. The history registry, models and router use separate data paths. CPU loopback timings do not establish mobile-device performance.

Cost is FP plus five times FN plus request, latency and cold-load charges. The profiled history scenario additionally prices maintaining the all-event registry at the existing per-millisecond coefficient. CI units are differences per 1,000 stream transactions. Strict queue comparisons re-rank inside circular three-day resamples. The missing-key fallback is an exploratory result derived from the same historical cohorts.
