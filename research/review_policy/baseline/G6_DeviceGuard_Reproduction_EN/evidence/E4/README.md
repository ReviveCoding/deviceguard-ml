# DeviceGuard G6 E4

Read RESULTS_KO.md for the experimental findings. The tables directory contains UTF-8 CSV files. The data directory contains aggregate machine-readable evidence. The reproduce directory contains the policy lock and analysis programs. SHA256SUMS covers every other file in this package.

## Data and code

The IEEE study uses the existing G6 research checkout at commit 09e190728f563077f54751bcf742b8b5d61f3c55 and its verified E1 and E3 inputs. The external study uses a separate source-specific scorer with the same review policies. The official IEEE test file supports workload measurement. Its fraud targets are unavailable. [IEEE-CIS competition data](https://www.kaggle.com/c/ieee-fraud-detection/data) · [Fraud ecommerce](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce) · [Amazon Science Fraud Dataset Benchmark](https://github.com/amazon-science/fraud-dataset-benchmark)

The native archive and transaction-level data are required separately. The external ZIP SHA-256 is eb00e6c41cd830dbeff3acd77056aa1beb0861fc3f47109c49ccc5704ff749e2. Keep that ZIP beside this README for the standalone external study. The archived E3 evidence SHA-256 is fc0ddec52eb72a689a130ddf4ce86c02cd69075bf20dd11312ce4dc29b8f7965. The locked policy specification has SHA-256 93967397ee0e256122fe191b4088123eabf2979c54aa13695fd57dbc250f09e4.

## Reproduce the studies

The reference run used Python 3.11.16, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.3 and scikit-learn 1.5.2 in the G6 environment. Set G6_REPO to the original checkout and G6_DATA to its runtime directory. The native study expects the E1 confirmation inputs, E3 model binaries and scores beneath those directories. The procedure uses CPU execution. Timing measurements depend on the host.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
python reproduce/evaluate_policies.py external
python reproduce/evaluate_policies.py native
python reproduce/evaluate_routing.py
python reproduce/verify_scores.py
python reproduce/calibration_sensitivity.py
```

The first command works with the public external ZIP and Python dependencies alone. Program outputs are written beside the reproduction scripts. The main policy comparison, the ensemble of delayed reporting assumptions and the matched-budget routing comparisons are separate evaluations. The change in classification loss between two policies equals their change in reviews minus six times their change in captured fraud for this specific cost ratio. A negative signed loss difference favors the first policy.

## Check the delivered evidence

```sh
python reproduce/check_bundle.py
```

The check uses the standard library. It reconciles daily counts, costs, both sides of every queue exchange, hard caps, routed review/call matching and the label availability of the official follow-on stream. Interval endpoints in the CSV files are in scenario cost or captured cases per 1,000 transactions, according to the column heading. Bootstrap intervals describe sampling variation within each recorded period. The decision-change group proportions in JSON also include descriptive Wilson intervals.

The held-date sequence in the native diagnostics array is refit3, refit4, refit5, older_cal, older_policy, dev and final. The external array has one held period. A missing precision or fraud count in an unlabelled stream is left empty. Score adjustments using 0, 7 and 30 days of simulated label delay are explored separately from the three locked policies.

