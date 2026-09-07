"""Bounded retry for XGBoost classifier Core ML conversion."""

from __future__ import annotations

import json

import coremltools as ct
from xgboost import XGBClassifier

from .config import Paths
from .features import EDGE_FEATURES
from .governance import append_jsonl, experiment_record, sha256_file, write_json


def repair_tree_export(paths: Paths) -> None:
    evidence_path = paths.repo / "artifacts" / "coreml_export.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    model = XGBClassifier()
    model.load_model(paths.models / "open_core_v21" / "xgboost_cuda.json")
    target = paths.repo / "artifacts" / "coreml" / "XGBoostBaseline.mlmodel"
    try:
        converted = ct.converters.xgboost.convert(
            model,
            feature_names=EDGE_FEATURES,
            mode="classifier",
            class_labels=[0, 1],
        )
        converted.save(target)
        evidence["tree_export"] = {
            "status": "PASS",
            "path": str(target),
            "sha256": sha256_file(target),
            "size_bytes": target.stat().st_size,
            "spec_type": converted.get_spec().WhichOneof("Type"),
            "bounded_retry": "classifier wrapper with explicit class labels",
        }
        status, failure = "PASS", None
    except Exception as error:
        evidence["tree_export"] = {
            "status": "FAIL",
            "error": repr(error),
            "bounded_retry": "classifier wrapper with explicit class labels",
        }
        status, failure = "FAIL", repr(error)
    write_json(evidence_path, evidence)
    lifecycle_path = paths.repo / "artifacts" / "lifecycle.json"
    lifecycle = json.loads(lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["bindings"]["coreml_hash"] = evidence["tree_export"].get("sha256")
    write_json(lifecycle_path, lifecycle)
    append_jsonl(
        paths.repo / "EXPERIMENT_LEDGER.jsonl",
        experiment_record(
            "E29-TREE-RETRY",
            status,
            "ANALYSIS",
            paths.repo,
            [str(evidence_path)],
            evidence["tree_export"],
            failure,
        ),
    )
    print(json.dumps(evidence["tree_export"], indent=2))
