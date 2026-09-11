"""Run frozen V7 calibration and converter-compatible XGBoost development."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from deviceguard.v7.core import (
    EVIDENCE_CLASS,
    fit_calibrators,
    metrics,
    policy_threshold,
    reliability_table,
    select_calibrator,
    sha256,
)

ROLES = ("VALIDATION", "CALIBRATION", "POLICY", "CANDIDATE_SELECTION")
FEATURES = (
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
)


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def load(runtime: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    root = runtime / "data/curated/v5"
    role_file = np.load(runtime / "data/validated/v5/role_indices.npz")
    return (
        np.load(root / "ieee_edge_float32.npy", mmap_mode="r"),
        np.load(root / "labels.npy", mmap_mode="r"),
        np.load(root / "transaction_dt.npy", mmap_mode="r"),
        {name: role_file[name] for name in role_file.files},
    )


def calibration_result(
    raw_scores: dict[str, np.ndarray], labels: np.ndarray, indices: dict[str, np.ndarray]
) -> tuple[Any, float, dict[str, Any]]:
    calibration_labels = np.asarray(labels[indices["CALIBRATION"]], dtype=np.int8)
    calibrators = fit_calibrators(raw_scores["CALIBRATION"], calibration_labels)
    candidates = []
    for name, calibrator in calibrators.items():
        values = calibrator.predict(raw_scores["CALIBRATION"])
        row = metrics(calibration_labels, values, 1.0)
        candidates.append({"method": name, **row})
    selected = select_calibrator(candidates)
    calibrator = calibrators[selected]
    policy_scores = calibrator.predict(raw_scores["POLICY"])
    threshold = policy_threshold(labels[indices["POLICY"]], policy_scores)
    role_metrics = {}
    reliability = {}
    for role in ROLES:
        values = calibrator.predict(raw_scores[role])
        role_metrics[role] = metrics(labels[indices[role]], values, threshold)
        reliability[role] = reliability_table(labels[indices[role]], values)
    result = {
        "candidates_on_calibration_only": candidates,
        "selected_method": selected,
        "selection_role": "CALIBRATION",
        "threshold": threshold,
        "threshold_role": "POLICY",
        "role_metrics": role_metrics,
        "reliability": reliability,
    }
    return calibrator, threshold, result


def compact(repo: Path, runtime: Path) -> dict[str, Any]:
    import torch

    from deviceguard.v6.core import CompactMLP, predict_mlp, standardized

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for V7 compact-model rescoring")
    x, y, _, indices = load(runtime)
    source = runtime / "models/v6/compact_mlp_distilled.pt"
    source_sha = sha256(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    metadata = checkpoint["metadata"]
    model = CompactMLP(14, tuple(metadata["hidden"]))
    model.load_state_dict(checkpoint["state_dict"])
    mean = np.asarray(metadata["mean"], dtype=np.float32)
    std = np.asarray(metadata["std"], dtype=np.float32)
    raw_scores = {}
    score_root = runtime / "runs/v7/development_scores"
    started = time.perf_counter()
    for role in ROLES:
        values = predict_mlp(
            model,
            standardized(np.asarray(x[indices[role]], dtype=np.float32), mean, std),
            device="cuda",
        )
        raw_scores[role] = values
        score_root.mkdir(parents=True, exist_ok=True)
        np.save(score_root / f"compact_raw__{role}.npy", values.astype(np.float32))
    calibrator, threshold, calibration = calibration_result(raw_scores, y, indices)
    model_root = runtime / "models/v7"
    model_root.mkdir(parents=True, exist_ok=True)
    calibrator_path = model_root / "compact_calibrator.joblib"
    joblib.dump(calibrator, calibrator_path)
    for role in ROLES:
        values = calibrator.predict(raw_scores[role])
        np.save(score_root / f"compact_calibrated__{role}.npy", values.astype(np.float32))
    result = {
        "status": "PASS_DEVELOPMENT_ONLY",
        "evidence_class": EVIDENCE_CLASS,
        "source_model": {"path": str(source), "sha256": source_sha, "modified": False},
        "source_model_loaded_read_only": True,
        "cuda": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
        },
        "seconds": time.perf_counter() - started,
        "calibration": calibration,
        "calibrator": {"path": str(calibrator_path), "sha256": sha256(calibrator_path)},
        "threshold": threshold,
        "locked_role_read": False,
    }
    write(repo / "artifacts/v7/CALIBRATION_DEVELOPMENT.json", result)
    return result


def xgboost_mode(repo: Path, runtime: Path) -> dict[str, Any]:
    import coremltools as ct
    import xgboost as xgb
    from sklearn.metrics import average_precision_score

    x, y, _, indices = load(runtime)
    fit_index = indices["FIT"]
    validation_index = indices["VALIDATION"]
    x_fit = np.asarray(x[fit_index], dtype=np.float32)
    y_fit = np.asarray(y[fit_index], dtype=np.int8)
    x_validation = np.asarray(x[validation_index], dtype=np.float32)
    y_validation = np.asarray(y[validation_index], dtype=np.int8)
    negative, positive = np.bincount(y_fit.astype(np.int64), minlength=2)
    configs = [
        {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.08},
        {"n_estimators": 450, "max_depth": 6, "learning_rate": 0.05},
        {"n_estimators": 600, "max_depth": 8, "learning_rate": 0.03},
    ]
    trials = []
    models = []
    for config in configs:
        started = time.perf_counter()
        model = xgb.XGBClassifier(
            **config,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="gpu_hist",
            predictor="gpu_predictor",
            max_bin=256,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=float(negative / positive),
            random_state=20260911,
            n_jobs=4,
        )
        model.fit(
            x_fit,
            y_fit,
            eval_set=[(x_validation, y_validation)],
            verbose=False,
            early_stopping_rounds=40,
        )
        score = model.predict_proba(x_validation)[:, 1]
        trials.append(
            {
                "parameters": config,
                "validation_ap": float(average_precision_score(y_validation, score)),
                "best_iteration": int(model.best_iteration),
                "seconds": time.perf_counter() - started,
                "device": "CUDA_gpu_hist",
            }
        )
        models.append(model)
    best = max(range(len(trials)), key=lambda index: trials[index]["validation_ap"])
    model = models[best]
    model_root = runtime / "models/v7"
    score_root = runtime / "runs/v7/development_scores"
    model_root.mkdir(parents=True, exist_ok=True)
    score_root.mkdir(parents=True, exist_ok=True)
    source_path = model_root / "xgboost_coreml_compat_v7.json"
    model.save_model(source_path)
    raw_scores = {}
    for role in ROLES:
        values = np.asarray(
            model.predict_proba(np.asarray(x[indices[role]], dtype=np.float32))[:, 1]
        )
        raw_scores[role] = values
        np.save(score_root / f"xgboost_coreml_compat_raw__{role}.npy", values.astype(np.float32))
    calibrator, threshold, calibration = calibration_result(raw_scores, y, indices)
    calibrator_path = model_root / "xgboost_coreml_compat_calibrator.joblib"
    joblib.dump(calibrator, calibrator_path)
    for role in ROLES:
        values = calibrator.predict(raw_scores[role])
        np.save(
            score_root / f"xgboost_coreml_compat_calibrated__{role}.npy",
            values.astype(np.float32),
        )
    coreml_path = repo / "artifacts/v7/coreml/xgboost_coreml_compat_v7.mlmodel"
    coreml_path.parent.mkdir(parents=True, exist_ok=True)
    converted = ct.converters.xgboost.convert(
        model,
        feature_names=list(FEATURES),
        target="fraud",
        mode="classifier",
        class_labels=[0, 1],
    )
    converted.save(str(coreml_path))
    loaded = ct.models.MLModel(str(coreml_path), skip_model_load=True)
    spec = loaded.get_spec()
    result = {
        "status": "PASS_DEVELOPMENT_AND_STATIC_CONVERSION",
        "evidence_class": EVIDENCE_CLASS,
        "candidate_name": "xgboost_coreml_compat_v7",
        "distinct_from_v6_scientific_xgboost": True,
        "trial_ceiling": 3,
        "trials": trials,
        "selected_trial": best,
        "versions": {"xgboost": xgb.__version__, "coremltools": ct.__version__},
        "source_model": {
            "path": str(source_path),
            "sha256": sha256(source_path),
            "bytes": source_path.stat().st_size,
        },
        "calibration": calibration,
        "calibrator": {"path": str(calibrator_path), "sha256": sha256(calibrator_path)},
        "threshold": threshold,
        "coreml": {
            "path": str(coreml_path),
            "sha256": sha256(coreml_path),
            "bytes": coreml_path.stat().st_size,
            "model_type": spec.WhichOneof("Type"),
            "specification_version": spec.specificationVersion,
            "inputs": [item.name for item in spec.description.input],
            "outputs": [item.name for item in spec.description.output],
            "runtime": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
        },
        "locked_role_read": False,
    }
    write(repo / "artifacts/v7/COREML_XGBOOST_DEVELOPMENT.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("compact", "xgboost"))
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    runtime = Path(os.environ["DEVICEGUARD_RUNTIME_ROOT"])
    result = compact(repo, runtime) if args.mode == "compact" else xgboost_mode(repo, runtime)
    print(json.dumps({"mode": args.mode, "status": result["status"]}))


if __name__ == "__main__":
    main()
