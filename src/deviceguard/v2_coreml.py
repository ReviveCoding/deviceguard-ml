"""Bounded structural Core ML export for the frozen v2 lifecycle champion."""

from __future__ import annotations

import json
from typing import Any

import coremltools as ct
from xgboost import XGBClassifier

from .config import Paths
from .features import EDGE_FEATURES
from .governance import sha256_file, utc_now, write_json


def export_v2_xgboost(paths: Paths) -> dict[str, Any]:
    source = paths.models / "v2/xgboost.json"
    target = paths.repo / "artifacts/v2/coreml/XGBoostV2.mlmodel"
    target.parent.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {
        "attempted_at": utc_now(),
        "selected_model": "xgboost",
        "source": str(source),
        "source_sha256": sha256_file(source),
        "platform": "Linux/WSL",
        "coreml_runtime": "BLOCKED_EXTERNAL",
        "physical_apple_device": "BLOCKED_EXTERNAL",
    }
    try:
        model = XGBClassifier()
        model.load_model(source)
        converted = ct.converters.xgboost.convert(
            model,
            feature_names=EDGE_FEATURES,
            mode="classifier",
            class_labels=[0, 1],
        )
        converted.save(target)
        evidence.update(
            {
                "status": "PASS_STRUCTURAL_EXPORT",
                "path": str(target),
                "sha256": sha256_file(target),
                "size_bytes": target.stat().st_size,
                "spec_type": converted.get_spec().WhichOneof("Type"),
            }
        )
    except Exception as error:
        evidence.update({"status": "FAIL_UNSUPPORTED_CONVERSION", "error": repr(error)})
    write_json(paths.repo / "artifacts/v2/coreml_export_v2.json", evidence)
    return evidence


def main() -> None:
    result = export_v2_xgboost(Paths.from_environment())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
