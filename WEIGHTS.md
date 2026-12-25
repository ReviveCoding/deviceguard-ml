# Open-Core V2 XGBoost trees for simulated transactions

The V2 study retained XGBoost. This release provides the original Core ML export and a portable copy of its 450 trees for scoring the fourteen EDGE inputs. Both files describe the classifier before the separate policy calibration.

[edge-trees.json.gz](https://github.com/ReviveCoding/deviceguard-ml/releases/download/weights-open-core-v2/edge-trees.json.gz) · [XGBoostV2.mlmodel](https://github.com/ReviveCoding/deviceguard-ml/releases/download/weights-open-core-v2/XGBoostV2.mlmodel) · [SHA256SUMS](https://github.com/ReviveCoding/deviceguard-ml/releases/download/weights-open-core-v2/SHA256SUMS)

From the download directory, run `sha256sum --ignore-missing -c SHA256SUMS` on Linux to check the files you downloaded.

## Run on CPU

Download both model files into the repository root. The portable scorer runs on Python 3.11 with the standard library.

```bash
python scripts/infer_edge_v2.py --verify --coreml XGBoostV2.mlmodel
python scripts/infer_edge_v2.py --example > edge.csv
python scripts/infer_edge_v2.py --csv edge.csv
```

Use [the event-time feature builder](src/deviceguard/features.py) to construct one row per transaction. Supply exactly the fourteen headers in the example, with finite numeric values. Output follows input order. The all-zero example should give a class 1 score near 0.000236318.

The portable file stores a node array for each tree. A branch contains the feature index, strict upper bound, true child and false child. A leaf contains its contribution. The scorer sums the leaf values and applies the logistic function. The two example scores come from an independent traversal of the Core ML specification. The check covers finite inputs and the file identities. The macOS CI fixture in this repository exercises a different model from V7.

## Check the V2 comparison

`--verify` also checks the stored selection and the agreement of the 1% target results with the release gates in [the locked summary](artifacts/v2/final_v2_results.json). The original calibrated policy achieved average precision 0.171549, fraud capture 18.2039% and observed legitimate friction 0.9044% on simulated transactions.

Recomputing those rates requires the historical labeled stream, calibrator and policy threshold. Follow the [Open-Core environment instructions](README.md#reproduce-the-software-checks) with the original runtime. A closed run can return cached results. The raw tree scores alone do not recover the policy decisions. See [the V2 decision](reports/v2/FINAL_V2_DECISION.md) for the comparator and selection rules.
