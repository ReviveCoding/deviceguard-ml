"""Check the pinned E1 export with synthetic inputs and both decision branches."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from review_routing import ROUTING
from assets import (Forest, LARGE, ORDER, ROOT, digest, encode_row as frozen_encode,
                    read_json)

THRESHOLD = 1 / 6
CHALLENGE = Path(__file__).with_name("coreml_decision_fixture.json")


def encode_row(values, rules):
    if len(values) != len(ORDER) or len(rules) != len(ORDER):
        raise ValueError(f"Expected {len(ORDER)} ordered features and encoding rules")
    return frozen_encode(values, rules)


def compare(source, exported, curve, tolerance=1e-6):
    source, exported = np.asarray(source), np.asarray(exported)
    if (source.ndim != 1 or source.size == 0 or source.shape != exported.shape
            or not np.isfinite(source).all() or not np.isfinite(exported).all()):
        raise ValueError("Incomplete parity inputs")
    error = float(np.max(np.abs(source - exported)))
    reference = np.interp(source, curve["x"], curve["y"]) >= THRESHOLD
    decisions = np.interp(exported, curve["x"], curve["y"]) >= THRESHOLD
    if error > tolerance or not np.array_equal(reference, decisions):
        raise ValueError("Source/export score or calibrated decision mismatch")
    return dict(rows=len(source), max_abs=error, flags=int(decisions.sum()),
                allows=int((~decisions).sum()), flips=0)


def checks(forest, native_challenge=None, apple_model=None):
    fx = ROOT / "ci/coreml/synthetic_inputs.json"
    expected_file = "ci/coreml/expected_source_outputs.json"
    freeze = read_json(ROUTING / "freeze.json")
    if digest(ROOT / expected_file) != freeze["versions"][expected_file]:
        raise ValueError("Unverified native source expectations")
    expected = read_json(ROOT / expected_file)
    if digest(fx) != expected["synthetic_inputs_sha256"]:
        raise ValueError("Source fixture input digest mismatch")
    fixture = read_json(fx)
    rows = fixture["rows"]
    if ([r["fixture_id"] for r in rows] != [r["fixture_id"] for r in expected["scores"]]
            or fixture["feature_order"] != ORDER or len(forest.roots) != expected["serialized_tree_rounds"]):
        raise ValueError("Source fixture contract mismatch")
    curve = freeze["route_curves"]["server"]
    source = np.array([r["score"] for r in expected["scores"]])
    x = np.array([[r["features"][k] for k in ORDER] for r in rows], np.float32)
    actual = forest.score(x)
    deployed = compare(source, actual, curve, expected["absolute_tolerance"])

    # Independently saved native scores exercise both branches with a test-only map.
    # This fixed synthetic calibration spans the decision boundary on the saved rows.
    boundary_curve = {"x":[0., .09, .11, 1.], "y":[0., THRESHOLD-.01, THRESHOLD+.01, 1.]}
    branch = compare(source, actual, boundary_curve, expected["absolute_tolerance"])
    if min(branch["flags"], branch["allows"]) == 0:
        raise ValueError("Both calibrated decisions must be exercised")

    challenge = read_json(CHALLENGE)
    synthetic = np.asarray([r["features"] for r in challenge["rows"]], np.float32)
    raw = forest.score(synthetic)
    ref = np.array([forest.reference(row, len(forest.roots)) for row in synthetic])
    export_check = compare(ref, raw, curve, 1e-14)
    decisions = np.interp(raw, curve["x"], curve["y"]) >= THRESHOLD
    if (not np.array_equal(decisions, [r["flag"] for r in challenge["rows"]])
            or min(export_check["allows"], export_check["flags"]) == 0):
        raise ValueError("Deployed-calibration decision coverage changed")
    native = None
    challenge_source = None
    if native_challenge is not None:
        oracle = read_json(native_challenge)
        if (oracle["source_model_sha256"] != expected["source_model_sha256"]
                or oracle["serialized_tree_rounds"] != len(forest.roots)
                or oracle["fixture_sha256"] != digest(CHALLENGE)
                or [r["fixture_id"] for r in oracle["scores"]] != [r["id"] for r in challenge["rows"]]):
            raise ValueError("Unbound native challenge scores")
        challenge_source = [r["score"] for r in oracle["scores"]]
        native = compare(challenge_source, raw, curve, expected["absolute_tolerance"])
    apple = None
    if apple_model is not None:
        def predict(matrix):
            return [apple_model.predict(dict(zip(ORDER, map(float, row), strict=True)))
                    ["classProbability"][1] for row in matrix]
        apple_fixture = predict(x)
        apple_challenge = predict(synthetic)
        apple = dict(native_fixture=compare(source, apple_fixture, curve),
                     native_test_map=compare(source, apple_fixture, boundary_curve),
                     export_challenge=compare(ref, apple_challenge, curve),
                     native_challenge=compare(challenge_source, apple_challenge, curve)
                     if native is not None else None)
    return dict(native275_deployed_map=deployed, native275_test_map=branch,
                export_reference_deployed_challenge=export_check, native275_challenge=native,
                apple_runtime=apple)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-challenge", type=Path)
    parser.add_argument("--apple", action="store_true", help="Also exercise the macOS Core ML CPU runtime")
    parser.add_argument("--score-row", type=Path, help="JSON array of 14 current fields")
    parser.add_argument("--rules", type=Path, help="Frozen feature_rules.json for the row")
    args = parser.parse_args()
    if bool(args.score_row) != bool(args.rules) or (args.score_row and (args.native_challenge or args.apple)):
        parser.error("Supply --score-row and --rules together, or run the fixture checks")
    if digest(ROOT / LARGE) != read_json(ROUTING / "freeze.json")["versions"][LARGE]:
        raise ValueError("Frozen export digest mismatch")
    with tempfile.TemporaryDirectory() as work:
        forest = Forest(Path(work))
        if args.score_row:
            row = encode_row(read_json(args.score_row), read_json(args.rules))
            raw = float(forest.score(row)[0])
            curve = read_json(ROUTING / "freeze.json")["route_curves"]["server"]
            calibrated = float(np.interp(raw, curve["x"], curve["y"]))
            result = dict(raw=raw, calibrated=calibrated, flag=calibrated >= THRESHOLD)
        else:
            apple = None
            if args.apple:
                import coremltools as ct
                apple = ct.models.MLModel(str(ROOT / LARGE), compute_units=ct.ComputeUnit.CPU_ONLY)
            result = checks(forest, args.native_challenge, apple)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
