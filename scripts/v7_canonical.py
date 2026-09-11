#!/usr/bin/env python3
"""Perform the single Freeze-B-bound V7 IEEE-CIS canonical readout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")
sys.path.insert(0, str(REPO / "src"))

from deviceguard.v7.core import (  # noqa: E402
    expected_calibration_error,
    metrics,
    reliability_table,
    sha256,
)

SEED = 20260911


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def score_xgboost() -> None:
    import xgboost as xgb

    roles = np.load(RUNTIME / "data/validated/v5/role_indices.npz")
    index = roles["LOCKED_FUTURE_V5"]
    x = np.load(RUNTIME / "data/curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    model_path = RUNTIME / "models/v7/xgboost_coreml_compat_v7.json"
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    scores = model.predict_proba(np.asarray(x[index], dtype=np.float32))[:, 1]
    output = RUNTIME / "runs/v7/canonical_scores/xgboost_coreml_compat_raw.npy"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise RuntimeError("canonical XGBoost scores already exist; refusing second readout")
    np.save(output, scores.astype(np.float32))
    print(
        json.dumps(
            {"status": "PASS_SINGLE_XGBOOST_SCORE", "rows": len(scores), "sha256": sha256(output)}
        )
    )


def amount_capture(labels: np.ndarray, decision: np.ndarray, amount: np.ndarray) -> float:
    fraud = labels == 1
    denominator = float(np.asarray(amount[fraud], dtype=np.float64).sum())
    return float(np.asarray(amount[fraud & decision], dtype=np.float64).sum() / denominator)


def stable_budget(scores: np.ndarray, fraction: float) -> np.ndarray:
    """Reproduce the immutable V6 index-stable top-fraction policy."""
    count = max(1, int(np.floor(fraction * len(scores))))
    indices = np.arange(len(scores))
    order = np.lexsort((indices, -np.asarray(scores, dtype=np.float64)))
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:count]] = True
    return selected


def bootstrap(labels: np.ndarray, scores: dict[str, np.ndarray]) -> dict[str, Any]:
    blocks = np.array_split(np.arange(len(labels)), 24)
    rng = np.random.default_rng(SEED)
    samples = {
        model: {metric: [] for metric in ("average_precision", "roc_auc", "brier", "ece")}
        for model in scores
    }
    for _ in range(500):
        selected = rng.integers(0, len(blocks), size=len(blocks))
        index = np.concatenate([blocks[int(item)] for item in selected])
        y = labels[index]
        for model, model_scores in scores.items():
            p = model_scores[index]
            samples[model]["average_precision"].append(float(average_precision_score(y, p)))
            samples[model]["roc_auc"].append(float(roc_auc_score(y, p)))
            samples[model]["brier"].append(float(brier_score_loss(y, p)))
            samples[model]["ece"].append(expected_calibration_error(y, p))
    return {
        model: {
            metric: {
                "lower_95": float(np.quantile(values, 0.025)),
                "upper_95": float(np.quantile(values, 0.975)),
            }
            for metric, values in model_samples.items()
        }
        for model, model_samples in samples.items()
    }


def finalize() -> None:
    freeze_path = REPO / "configs/v7/V7_FREEZE_B.json"
    freeze = json.loads(freeze_path.read_text())
    output_path = REPO / "artifacts/v7/CANONICAL_RESULTS.json"
    if output_path.exists():
        raise RuntimeError("V7 canonical results already exist; refusing second readout")
    roles = np.load(RUNTIME / "data/validated/v5/role_indices.npz")
    locked = roles["LOCKED_FUTURE_V5"]
    labels_all = np.load(RUNTIME / "data/curated/v5/labels.npy", mmap_mode="r")
    features = np.load(RUNTIME / "data/curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    labels = np.asarray(labels_all[locked], dtype=np.int8)
    amount = np.asarray(features[locked, 0], dtype=np.float64)

    v6_raw_path = RUNTIME / "runs/v6/locked_scores/compact_mlp_distilled__LOCKED_FUTURE_V5.npy"
    if sha256(v6_raw_path) != "d44358b06a12e4384ff4eeeceb736558bb5196dbb30b3bb9bad7c1157cdcfede":
        raise RuntimeError("immutable V6 compact locked-score hash mismatch")
    compact_raw = np.asarray(np.load(v6_raw_path), dtype=np.float64)
    compact_calibrator = joblib.load(RUNTIME / "models/v7/compact_calibrator.joblib")
    compact_calibrated = compact_calibrator.predict(compact_raw)

    xgb_raw_path = RUNTIME / "runs/v7/canonical_scores/xgboost_coreml_compat_raw.npy"
    xgb_raw = np.asarray(np.load(xgb_raw_path), dtype=np.float64)
    xgb_calibrator = joblib.load(RUNTIME / "models/v7/xgboost_coreml_compat_calibrator.joblib")
    xgb_calibrated = xgb_calibrator.predict(xgb_raw)

    thresholds = {
        "v6_compact_raw": None,
        "v7_compact_calibrated": float(freeze["compact_calibration"]["threshold"]),
        "v7_xgboost_coreml_compat_calibrated": float(freeze["xgboost_calibration"]["threshold"]),
    }
    score_map = {
        "v6_compact_raw": compact_raw,
        "v7_compact_calibrated": compact_calibrated,
        "v7_xgboost_coreml_compat_calibrated": xgb_calibrated,
    }
    results = {}
    for name, scores in score_map.items():
        if name == "v6_compact_raw":
            decision = stable_budget(scores, 0.01)
            row = metrics(labels, scores, float("inf"))
            fraud = labels == 1
            legitimate = ~fraud
            row.update(
                {
                    "fraud_capture": float(decision[fraud].mean()),
                    "legitimate_friction": float(decision[legitimate].mean()),
                    "review_precision": float(labels[decision].mean()),
                    "queue_size": int(decision.sum()),
                    "policy": "immutable V6 stable top 1% of all rows",
                }
            )
        else:
            threshold = float(thresholds[name])
            decision = scores >= threshold
            row = metrics(labels, scores, threshold)
        row["amount_weighted_descriptive_capture"] = amount_capture(labels, decision, amount)
        row["reliability"] = reliability_table(labels, scores)
        results[name] = row
    score_path = RUNTIME / "runs/v7/canonical_scores/v7_calibrated_scores.npz"
    np.savez_compressed(
        score_path,
        labels=labels,
        compact_calibrated=compact_calibrated.astype(np.float32),
        xgboost_calibrated=xgb_calibrated.astype(np.float32),
    )
    output = {
        "status": "PASS_CANONICAL_READOUT",
        "protocol_id": freeze["protocol_id"],
        "evidence_class": "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
        "locked_role": "LOCKED_FUTURE_V5",
        "locked_readout_count": 1,
        "freeze_b": {"path": str(freeze_path), "sha256": sha256(freeze_path)},
        "deployment_candidate_selected_before_readout": freeze["deployment_selection"]["selected"],
        "thresholds": thresholds,
        "results": results,
        "uncertainty": {
            "method": "24 contiguous TransactionDT-block bootstrap",
            "replicates": 500,
            "confidence": 0.95,
            "intervals": bootstrap(labels, score_map),
        },
        "predictions": {
            "v6_raw_reused_read_only": {"path": str(v6_raw_path), "sha256": sha256(v6_raw_path)},
            "xgboost_raw": {"path": str(xgb_raw_path), "sha256": sha256(xgb_raw_path)},
            "v7_calibrated": {"path": str(score_path), "sha256": sha256(score_path)},
        },
        "claim_boundary": (
            "descriptive prespecified reanalysis; not prospective or virgin holdout evidence"
        ),
    }
    write(output_path, output)
    print(json.dumps({"status": output["status"], "results": results}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("score-xgboost", "finalize"))
    args = parser.parse_args()
    if args.mode == "score-xgboost":
        score_xgboost()
    else:
        finalize()


if __name__ == "__main__":
    main()
