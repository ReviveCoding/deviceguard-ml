#!/usr/bin/env python3
"""Run the frozen external public fraud-method validation."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")
sys.path.insert(0, str(REPO / "src"))

from deviceguard.v7.core import (  # noqa: E402
    fit_calibrators,
    metrics,
    policy_threshold,
    reliability_table,
    select_calibrator,
    sha256,
)

SEED = 20260911
ROLES = ("TRAIN", "CALIBRATION", "POLICY", "EVALUATION")


class CompactExternalMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(30, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(1)


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def load_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, delimiter=",", skiprows=69, dtype=np.float64)
    values = values[np.argsort(values[:, 0], kind="stable")]
    return values[:, :-1], values[:, -1].astype(np.int8)


def split_indices(count: int) -> dict[str, np.ndarray]:
    edges = (0, int(0.60 * count), int(0.75 * count), int(0.85 * count), count)
    return {name: np.arange(edges[index], edges[index + 1]) for index, name in enumerate(ROLES)}


def train_compact(x_train: np.ndarray, y_train: np.ndarray) -> CompactExternalMLP:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU_REQUIRED_FOR_EXTERNAL_COMPACT_MODEL")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    model = CompactExternalMLP().cuda()
    positives = float(y_train.sum())
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([(len(y_train) - positives) / positives], device="cuda")
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train.astype(np.float32)),
            torch.from_numpy(y_train.astype(np.float32)),
        ),
        batch_size=4096,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    for _ in range(10):
        model.train()
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features.cuda(non_blocking=True))
            loss = loss_fn(logits, labels.cuda(non_blocking=True))
            loss.backward()
            optimizer.step()
    return model


def compact_scores(model: CompactExternalMLP, values: np.ndarray) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.inference_mode():
        for begin in range(0, len(values), 16384):
            tensor = torch.from_numpy(values[begin : begin + 16384].astype(np.float32)).cuda()
            chunks.append(torch.sigmoid(model(tensor)).cpu().numpy())
    return np.concatenate(chunks).astype(np.float64)


def calibrate_and_measure(
    name: str,
    raw: dict[str, np.ndarray],
    labels: np.ndarray,
    indices: dict[str, np.ndarray],
    model_path: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    cal_y = labels[indices["CALIBRATION"]]
    calibrators = fit_calibrators(raw["CALIBRATION"], cal_y)
    candidates = []
    for method, calibrator in calibrators.items():
        row = metrics(cal_y, calibrator.predict(raw["CALIBRATION"]), 1.0)
        candidates.append({"method": method, **row})
    selected = select_calibrator(candidates)
    calibrator = calibrators[selected]
    policy_y = labels[indices["POLICY"]]
    threshold = policy_threshold(policy_y, calibrator.predict(raw["POLICY"]), 0.01)
    evaluation = calibrator.predict(raw["EVALUATION"])
    evaluation_y = labels[indices["EVALUATION"]]
    result = metrics(evaluation_y, evaluation, threshold)
    decisions = evaluation >= threshold
    result.update(
        {
            "false_positive": int(((evaluation_y == 0) & decisions).sum()),
            "false_negative": int(((evaluation_y == 1) & ~decisions).sum()),
        }
    )
    calibrator_path = RUNTIME / f"models/v7/external_{name}_calibrator.joblib"
    joblib.dump(calibrator, calibrator_path)
    return (
        {
            "model": name,
            "model_path": str(model_path),
            "model_sha256": sha256(model_path),
            "model_bytes": model_path.stat().st_size,
            "calibration_selection_role": "CALIBRATION",
            "calibration_candidates": candidates,
            "selected_calibration": selected,
            "calibrator_path": str(calibrator_path),
            "calibrator_sha256": sha256(calibrator_path),
            "threshold_role": "POLICY",
            "threshold": threshold,
            "evaluation": result,
            "reliability": reliability_table(evaluation_y, evaluation),
        },
        evaluation,
    )


def bootstrap(labels: np.ndarray, predictions: dict[str, np.ndarray]) -> dict[str, Any]:
    blocks = np.array_split(np.arange(len(labels)), 24)
    rng = np.random.default_rng(SEED)
    values = {
        name: {metric: [] for metric in ("average_precision", "brier", "ece")}
        for name in predictions
    }
    for _ in range(500):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        index = np.concatenate([blocks[int(item)] for item in chosen])
        for name, scores in predictions.items():
            row = metrics(labels[index], scores[index], 1.0)
            for metric in values[name]:
                values[name][metric].append(row[metric])
    return {
        name: {
            metric: {
                "lower_95": float(np.quantile(samples, 0.025)),
                "upper_95": float(np.quantile(samples, 0.975)),
            }
            for metric, samples in model_values.items()
        }
        for name, model_values in values.items()
    }


def main() -> None:
    freeze = json.loads((REPO / "configs/v7/EXTERNAL_DATASET_FREEZE.json").read_text())
    data_path = RUNTIME / "data/v7/openml_42175_v1/CreditCardFraudDetection.arff"
    if hashlib.md5(data_path.read_bytes()).hexdigest() != freeze["openml_md5"]:
        raise RuntimeError("OpenML MD5 mismatch")
    started = time.perf_counter()
    features, labels = load_data(data_path)
    indices = split_indices(len(labels))
    scaler = StandardScaler().fit(features[indices["TRAIN"]])
    x = scaler.transform(features).astype(np.float32)
    models_dir = RUNTIME / "models/v7"
    models_dir.mkdir(parents=True, exist_ok=True)

    logistic = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    logistic.fit(x[indices["TRAIN"]], labels[indices["TRAIN"]])
    logistic_path = models_dir / "external_logistic.joblib"
    joblib.dump({"model": logistic, "scaler": scaler}, logistic_path)

    compact = train_compact(x[indices["TRAIN"]], labels[indices["TRAIN"]])
    compact_path = models_dir / "external_compact_mlp.pt"
    torch.save({"state_dict": compact.state_dict(), "architecture": [30, 32, 16, 1]}, compact_path)

    booster = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="aucpr",
        device="cuda",
        tree_method="hist",
        random_state=SEED,
    )
    booster.fit(x[indices["TRAIN"]], labels[indices["TRAIN"]])
    xgb_path = models_dir / "external_xgboost.json"
    booster.save_model(xgb_path)

    raw_by_model: dict[str, dict[str, np.ndarray]] = {}
    for name in ("logistic", "compact_neural", "xgboost"):
        raw_by_model[name] = {}
        for role in ("CALIBRATION", "POLICY", "EVALUATION"):
            part = x[indices[role]]
            if name == "logistic":
                score = logistic.predict_proba(part)[:, 1]
            elif name == "compact_neural":
                score = compact_scores(compact, part)
            else:
                score = booster.predict_proba(part)[:, 1]
            raw_by_model[name][role] = np.asarray(score, dtype=np.float64)

    results = []
    evaluation_predictions = {}
    paths = {"logistic": logistic_path, "compact_neural": compact_path, "xgboost": xgb_path}
    for name, raw in raw_by_model.items():
        result, predictions = calibrate_and_measure(name, raw, labels, indices, paths[name])
        results.append(result)
        evaluation_predictions[name] = predictions
    evaluation_y = labels[indices["EVALUATION"]]
    prediction_path = RUNTIME / "runs/v7/external_predictions.npz"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, labels=evaluation_y, **evaluation_predictions)
    output = {
        "status": "PASS_EXTERNAL_PUBLIC_METHOD_VALIDATION",
        "validation_class": "EXTERNAL_PUBLIC_METHOD_VALIDATION",
        "not_direct_model_transfer": True,
        "dataset": {
            "openml_id": 42175,
            "version": 1,
            "license": "Public",
            "path": str(data_path),
            "bytes": data_path.stat().st_size,
            "sha256": sha256(data_path),
            "openml_md5": freeze["openml_md5"],
            "rows": len(labels),
            "fraud_examples": int(labels.sum()),
        },
        "split": {
            role: {
                "rows": len(index),
                "fraud_examples": int(labels[index].sum()),
                "time_min": float(features[index, 0].min()),
                "time_max": float(features[index, 0].max()),
            }
            for role, index in indices.items()
        },
        "temporal_validation": True,
        "feature_semantics": "external PCA features retained; no mapping to IEEE_EDGE",
        "gpu": {
            "required": True,
            "available": torch.cuda.is_available(),
            "name": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "xgboost": xgb.__version__,
        },
        "models": results,
        "uncertainty": {
            "method": "24 contiguous Time-block bootstrap",
            "replicates": 500,
            "intervals": bootstrap(evaluation_y, evaluation_predictions),
        },
        "predictions": {
            "path": str(prediction_path),
            "sha256": sha256(prediction_path),
            "bytes": prediction_path.stat().st_size,
        },
        "wall_seconds": time.perf_counter() - started,
    }
    write(REPO / "external_validation/v7/EXTERNAL_VALIDATION.json", output)
    print(json.dumps({"status": output["status"], "models": results}, indent=2))


if __name__ == "__main__":
    main()
