# DeviceGuard G6 fixed-path routing

This experiment replays IEEE-CIS transactions through a local CPU logistic scorer and a single-worker server scorer. The server reads the 275-tree V7 export. Both use the transaction-time IEEE_EDGE contract and a G6-specific 14-column encoding. A cached local decision resolves every missed deadline. The output is a shadow decision, allow or flag. Endpoint label-observation dates, live network logs, physical mobile-device measurements and human reviewer decisions are unavailable.

## Evidence and versions

The source repository revision is cb639e13f43dc06d7eea09cc444452a32584d54a. The original review-capacity and calibration reports are in reports/v7_ops/FINAL_OPERATIONAL_DEEPDIVE.md and reports/v7/CALIBRATION_REPORT.md. They remain on their historical protocols. The G6 artifacts are:

| File | Contents |
|---|---|
| freeze.json | Hashes, versioned components, fitted calibration and error tables, decision threshold, all development candidates, frozen policy and timing clock |
| results.json | Real host/loopback profile, conversion diagnostics, risk calibration, all 10 policy aggregates, FPR intervals and paired day-cluster intervals |
| verification.json | Two-run agreement on all 73 original per-request arrays, all primary aggregates and the common end-of-replay deadline |
| memory.json | Resident-memory baseline and increment in a separate Linux process loading the server inference layout |
| verify.py | Reconcile final actions/errors/bytes, exercise hidden-server-score substitution and prefix invariance, and test unknown-label accounting |

The Kaggle archive, transaction CSV, transaction IDs, transaction times and labels were verified against the historical hashes. The G6 feature array hash is 111196fe7ec7ce573b85f74e319a5190bb64d7672ad2bbd296130b7c8e3269a4. Independent reconstructions from the raw CSV and via staged Parquet produced the same G6 array. The historical matrix hash is d9f0466444079872cca5cab156c644023d3f729fc314f55c3615d465f2e8ec79. Use G6 as a new version of the input pipeline. The historical per-row encoded array and calibrator files were unavailable. All reported G6 calibrators were fitted for G6.

## Running the study

Run the following from the repository root on Linux with Python 3.11, a C compiler and an authorized copy of the IEEE-CIS competition archive. Use a private runtime for raw data and row-level outputs. The normal invocation fits simple error tables. It loads existing classification models, uses one CPU thread per numerical library and requires no GPU. The public Kaggle competition test file has no labels and is excluded.

```sh
python3.11 -m venv /tmp/deviceguard-g6-venv
/tmp/deviceguard-g6-venv/bin/pip install -r research/g6_routing/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
g6_python=/tmp/deviceguard-g6-venv/bin/python
g6_dir=research/g6_routing
g6_run=/tmp/deviceguard-g6-run
"$g6_python" "$g6_dir/run.py" --archive /path/to/ieee-fraud-detection.zip \
  --out "$g6_run" --summary "$g6_run/reproduced.json" --frozen-clock "$g6_dir/results.json"
"$g6_python" "$g6_dir/verify.py" --out "$g6_run" --summary "$g6_run/reproduced.json"
```

The frozen-clock option reuses the host profile for deterministic comparisons. Omit it to measure a fresh TCP server on 384 development requests, exercise a terminated connection and a real client timeout, and obtain a new timing condition. A fresh-clock run also writes server_layout.npz. With that layout, memory_probe.py accepts --layout, --kernel and --output to measure a single serving process separately. The implementation uses the Linux CPU reference evaluator for the serialized artifacts. The exported 275-tree scores match all 32 archived native XGBoost fixture scores within 1e-6. The 235-tree curve uses the reconstructed best-iteration prefix. The original 235-tree runtime was unavailable for a row-by-row native check.

## Protocol and accounting

- Use the sealed historical base-model FIT and VALIDATION roles. Fit isotonic route curves on CALIBRATION. On the first half of POLICY, fit local/server FP and FN rates in cells of device score, amount and local action. Shrink cells by 35 prior observations. On the second half, calibrate each route's total error. Select policy cutoffs and policy family on CANDIDATE_SELECTION. Freeze before the previously studied 59,054-row chronological final block.
- The decision threshold is 1/6 for the scenario in which a false negative costs 5 and a false positive costs 1. Terminal actions are retrospective shadow outputs. An underlying observed legitimate label defines the FPR denominator. Unknown labels are excluded from accuracy denominators. Intervention effects and real monetary cost are unestimated.
- All policies see the same arrivals, fault draws, worker count and service rules. The routing interface uses only the present encoded transaction, small-model score/action and, for the state policy, the current reservation and warm model state. Only the transport layer can use the returned large-model score. Server-all offers every request to the same worker. Budgeted selectors have one admission per complete five arrivals. Random chooses a position by seeded hash and fixed chooses the third arrival. Other selectors reserve the fifth position if the first four fail their threshold. A final partial block may differ by one call.
- The OvA comparator learns each machine route's conditional error and compares their calibrated probabilities of correctness. This is a machine-expert adaptation of Verma and Nalisnick. The cost-sensitive comparator compares expected FP and FN cost under the same online capacity. It implements the single-machine-expert decision analogue of DeCCaF. The published multi-human global assignment problem would require its own reviewer data and evaluation.
- Worker service, warm loopback residual, feature-to-action time and reload are profiled. The primary replay uses their medians. The original transaction clock is compressed to a development mean offered load of 1.5 for server-all. Silent response loss is stress-injected at 2%. The TCP smoke separately exercises EOF and timeout. The state selector uses estimated success, delay, request and reload costs. Queue expiry drops unstarted work. In-flight work consumes its reserved service and can return too late. Replies sent but late count as response bytes. All costs count application payload, excluding IP/TCP framing.
- The common evaluation cutoff is the last arrival plus the largest allowed local, selector, timeout and final scalar-action durations. Every final state and intermediate resource event is retained in final_ledger.npz in the private runtime. Unprocessed and held would require the absence of a terminal action by this cutoff. A successful cached fallback is complete. Marked fraud and review assignment have different meanings.
- FP intervals in results.json are Wilson 95% descriptive intervals. Weighted-loss differences use a paired bootstrap over 22 transaction-day groups and 2,000 draws. The final block previously supported other DeviceGuard research. No final labels guide G6 routing settings.

Verma and Nalisnick (2022) and Alves et al. (2024) describe the two deferral baselines. [Calibrated Learning to Defer](https://proceedings.mlr.press/v162/verma22c.html) · [DeCCaF](https://arxiv.org/abs/2403.06906)

The source transactions are available under the competition terms. [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data)

## G6 second experiment

The original V4 staging and V5 preprocessing functions rebuild 590,540 rows in source order. The rebuilt 14-column matrix matches G6 on every bit. Its SHA-256 differs from the historical V5 manifest. The historical V5-to-G6 change in model scores and decisions remains unresolved. `e2_evidence.json` records the bindings, input diagnostics, replay checks and aggregate results.

The paired replay uses the saved E1 calibration curves, routing tables, worker clock and transaction-indexed faults. An additional comparison allows a block to make zero calls when no transaction meets the frozen OvA threshold. On the previously studied final block, that rule made 4,841 calls against 11,811 under compulsory use. Weighted error was 10,711 versus 10,710. The device-only reference scored 10,525.

From the repository root, with an authorized archive and the E1 confirmation runtime from the first experiment, run the commands below. Use NumPy 2.2.6 with Polars 1.44.1 for the archived preprocessing and the E1 requirements for inference. In the research runtime, `npy2` contains the isolated NumPy 2.2.6 installation. Use a fresh reconstruction output directory.

```sh
G6_RUNTIME="$HOME/.local/share/deviceguard-g6"
G6_PYTHON="$G6_RUNTIME/env/bin/python"
export POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$G6_RUNTIME/npy2" "$G6_PYTHON" research/g6_routing/rebuild_v5_inputs.py \
  --archive "$G6_RUNTIME/data/ieee-fraud-detection.zip" --out "$G6_RUNTIME/rebuild_new"
"$G6_PYTHON" research/g6_routing/encoding_replay.py --e1 "$G6_RUNTIME/e1_confirm" \
  --rebuild "$G6_RUNTIME/rebuild_new" --out "$G6_RUNTIME/paired_new" --budget-ablation
```

If the historical V5 binary becomes available, pass its path through `--historical-matrix` to the replay. The loader verifies the historical file digest before scoring. The public evidence contains aggregate results. The authorized source data and request-level ledger stay in the private runtime.
