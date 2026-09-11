"""Execute the frozen synthetic V7 model fixture through macOS Core ML."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    import coremltools as ct

    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    b = json.loads((ROOT / "ci/coreml/MODEL_BINDING.json").read_text())
    i = json.loads((ROOT / b["synthetic_inputs"]["path"]).read_text())
    e = json.loads((ROOT / b["expected_source_outputs"]["path"]).read_text())
    model_path = ROOT / b["tracked_coreml_model"]["path"]
    for item, path in (
        (b["tracked_coreml_model"], model_path),
        (b["synthetic_inputs"], ROOT / b["synthetic_inputs"]["path"]),
        (b["expected_source_outputs"], ROOT / b["expected_source_outputs"]["path"]),
    ):
        if digest(path) != item["sha256"]:
            raise RuntimeError(f"fixture hash mismatch: {path}")
    model = ct.models.MLModel(str(model_path))
    spec = model.get_spec()
    names = [x.name for x in spec.description.input]
    if names != i["feature_order"] or any(
        x.type.WhichOneof("Type") != "doubleType" for x in spec.description.input
    ):
        raise RuntimeError("Core ML input contract mismatch")
    expected = {x["fixture_id"]: x["score"] for x in e["scores"]}
    errors = []
    for row in i["rows"]:
        probs = model.predict(row["features"])["classProbability"]
        actual = float(probs.get(1, probs.get("1")))
        errors.append(abs(actual - expected[row["fixture_id"]]))
    maximum = max(errors)
    if maximum > e["absolute_tolerance"]:
        raise RuntimeError(f"Core ML parity error {maximum} exceeds tolerance")
    result = {
        "schema_version": 1,
        "status": "PASS",
        "claim": "COREML_RUNTIME_MACOS_GITHUB_HOSTED = PASS",
        "commit": os.getenv("GITHUB_SHA"),
        "rows": len(errors),
        "max_absolute_error": maximum,
        "tolerance": e["absolute_tolerance"],
        "macos_version": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "coremltools_version": ct.__version__,
        "blocked_claims": [
            "PHYSICAL_IPHONE_RUNTIME",
            "NEURAL_ENGINE_BENCHMARK",
            "IPHONE_LATENCY",
            "IPHONE_MEMORY",
            "THERMAL_POWER",
            "APPLE_PAY_PRODUCTION",
        ],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
