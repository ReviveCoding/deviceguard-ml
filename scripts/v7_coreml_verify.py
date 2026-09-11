#!/usr/bin/env python3
"""Generate or verify V7 static Core ML evidence without runtime claims."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import coremltools as ct

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(path: Path) -> dict[str, Any]:
    records = [
        {"path": str(item.relative_to(path)), "bytes": item.stat().st_size, "sha256": digest(item)}
        for item in sorted(path.rglob("*"))
        if item.is_file()
    ]
    combined = hashlib.sha256(
        "\n".join(f"{row['path']}\0{row['sha256']}" for row in records).encode()
    ).hexdigest()
    return {
        "path": str(path),
        "tree_sha256": combined,
        "bytes": sum(row["bytes"] for row in records),
        "files": records,
    }


def inspect_model(path: Path) -> dict[str, Any]:
    model = ct.models.MLModel(str(path), skip_model_load=True)
    spec = model.get_spec()
    return {
        "model_type": spec.WhichOneof("Type"),
        "specification_version": spec.specificationVersion,
        "inputs": [item.name for item in spec.description.input],
        "outputs": [item.name for item in spec.description.output],
    }


def current() -> dict[str, Any]:
    xgboost = REPO / "artifacts/v7/coreml/xgboost_coreml_compat_v7.mlmodel"
    compact = REPO / "artifacts/v6/coreml/CompactMLP_FP16_iOS15.mlpackage"
    return {
        "status": "PASS_STATIC_COREML_LINUX",
        "coremltools_version": ct.__version__,
        "runtime": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
        "xcode_compile": "BLOCKED_EXTERNAL",
        "physical_apple_device": "BLOCKED_EXTERNAL",
        "neural_engine": "BLOCKED_EXTERNAL",
        "xgboost_coreml_compat_v7": {
            "path": str(xgboost.relative_to(REPO)),
            "bytes": xgboost.stat().st_size,
            "sha256": digest(xgboost),
            **inspect_model(xgboost),
            "calibration_policy": {
                "location": "separate governed scalar contract",
                "calibrator_sha256": digest(
                    RUNTIME / "models/v7/xgboost_coreml_compat_calibrator.joblib"
                ),
            },
        },
        "calibrated_compact_v7": {
            "static_source": tree(compact),
            **inspect_model(compact),
            "historical_v6_artifact_modified": False,
            "calibration_policy": {
                "location": "separate governed scalar contract; isotonic not embedded",
                "calibrator_sha256": digest(RUNTIME / "models/v7/compact_calibrator.joblib"),
            },
        },
        "combined_pipeline_fabricated": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = REPO / "artifacts/v7/COREML_STATIC_EVIDENCE.json"
    value = current()
    if args.write:
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    else:
        if json.loads(path.read_text()) != value:
            raise RuntimeError("Core ML static evidence mismatch")
    print("PASS_V7_COREML_STATIC_NO_RUNTIME_CLAIM")


if __name__ == "__main__":
    main()
