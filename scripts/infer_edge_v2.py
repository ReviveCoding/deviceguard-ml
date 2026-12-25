"""Score finite EDGE features with the frozen V2 tree ensemble."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/v2"
DIGEST = "9bdcd58bb8aee5f1003d648365f479f014fc153e15234297d847e5a13ce4a2b6"
COREML = "314a18578961b5299618ece7fecae4cb0cc258ab48c3b0811339a8c04a749e57"


def load(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Wrong V2 weight file")
    model = json.loads(gzip.decompress(raw))
    if model["source_sha256"] != COREML:
        raise ValueError("Wrong Core ML source")
    return model


def score(model, x):
    if len(x) != len(model["features"]) or not all(math.isfinite(v) for v in x):
        raise ValueError("Expected fourteen finite feature values")
    margin = 0.
    for tree in model["trees"]:
        node = tree[0]
        while isinstance(node, list):
            index, threshold, left, right = node
            node = tree[left if x[index] < threshold else right]
        margin += node
    return 1 / (1 + math.exp(-margin))


def verify(model, coreml):
    if hashlib.sha256(coreml.read_bytes()).hexdigest() != COREML:
        raise ValueError("Core ML source mismatch")
    examples = [([0.] * 14, 0.00023631754565570144),
                ([25., math.log1p(25), 0, 1, 4, 40, 9, -1.5, 0, 2, 40, 0, .01, 2],
                 0.0010781604736874574)]
    for x, target in examples:
        if not math.isclose(score(model, x), target, rel_tol=1e-10):
            raise ValueError("Tree replay failed")
    print(f"Verified {len(model['trees'])} trees on two synthetic inputs.")
    record = json.loads((DATA / "final_v2_results.json").read_bytes())
    gate, = [r for r in record["release_gates"] if r["model"] == "xgboost"]
    point, = [r for r in record["primary_results"] if r["model"] == "xgboost"
              and r["target_friction"] == .01]
    if record["selected_model"] != "xgboost" or record["v2_decision"] != "RETAIN_XGBOOST":
        raise ValueError("Unexpected locked selection")
    for field in ("fraud_capture", "novel_capture", "legitimate_friction"):
        if not math.isclose(point[field], gate[field]):
            raise ValueError("Inconsistent summary for " + field)
    print("Archived evaluation", json.dumps(gate, sort_keys=True))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=Path("edge-trees.json.gz"))
    cli.add_argument("--coreml", type=Path, default=DATA / "coreml/XGBoostV2.mlmodel")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path)
    group.add_argument("--example", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    model = load(args.weights)
    cols = model["features"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.verify:
        verify(model, args.coreml)
    elif args.example:
        writer.writerow(cols)
        writer.writerow([0] * len(cols))
    else:
        with args.csv.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if sorted(reader.fieldnames or []) != sorted(cols):
                cli.error("Use the fourteen headers from --example")
            writer.writerow(["row", "class_1_score"])
            for index, row in enumerate(reader):
                if None in row or None in row.values():
                    cli.error(f"Invalid row width at {index}")
                writer.writerow([index, score(model, [float(row[k]) for k in cols])])


if __name__ == "__main__":
    main()
