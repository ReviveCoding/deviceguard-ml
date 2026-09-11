"""Staged DeviceGuard V6 development and single canonical readout."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from deviceguard.v6.core import (
    EVIDENCE_CLASS,
    CompactAutoencoder,
    CompactMLP,
    block_bootstrap,
    clustered_clone,
    correlation_metrics,
    metric_summary,
    predict_mlp,
    pruned_clone,
    quantized_clone,
    serialize_state,
    sha256_file,
    stable_budget,
    standardize_fit,
    standardized,
    state_bytes,
    train_mlp,
)

SEED = 20260910
ROLES = ("VALIDATION", "CALIBRATION", "POLICY", "CANDIDATE_SELECTION")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_data(runtime: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    root = runtime / "data/curated/v5"
    x = np.load(root / "ieee_edge_float32.npy", mmap_mode="r")
    y = np.load(root / "labels.npy")
    times = np.load(root / "transaction_dt.npy")
    raw = np.load(runtime / "data/validated/v5/role_indices.npz")
    return x, y, times, {name: raw[name] for name in raw.files}


def score_xgb(model: xgb.Booster, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.inplace_predict(x), dtype=np.float64)


def save_scores(root: Path, model: str, role: str, scores: np.ndarray) -> dict[str, Any]:
    path = root / f"{model}__{role}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(scores, dtype=np.float32))
    return {"path": str(path), "sha256": sha256_file(path), "rows": len(scores)}


def score_autoencoder(model: CompactAutoencoder, x: np.ndarray, device: str = "cuda") -> np.ndarray:
    model = model.to(device).eval()
    output: list[np.ndarray] = []
    with torch.inference_mode():
        for begin in range(0, len(x), 16384):
            batch = torch.from_numpy(x[begin : begin + 16384]).to(device)
            error = ((model(batch) - batch) ** 2).mean(dim=1)
            output.append(error.float().cpu().numpy())
    return np.concatenate(output)


def train_autoencoder(x: np.ndarray) -> tuple[CompactAutoencoder, dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for frozen V6 autoencoder")
    torch.manual_seed(SEED)
    model = CompactAutoencoder(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    generator = torch.Generator().manual_seed(SEED + 8)
    started = time.perf_counter()
    updates = 0
    for _ in range(10):
        order = torch.randperm(len(x), generator=generator).numpy()
        for begin in range(0, len(order), 4096):
            batch = torch.from_numpy(x[order[begin : begin + 4096]]).cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(batch) - batch) ** 2).mean()
            loss.backward()
            optimizer.step()
            updates += 1
    return model, {"updates": updates, "seconds": time.perf_counter() - started}


def ap_interval_difference(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, times: np.ndarray
) -> dict[str, Any]:
    order = np.argsort(times, kind="stable")
    parts = [part for part in np.array_split(order, 24) if len(part)]
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(500):
        sample = np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))])
        values.append(
            float(
                average_precision_score(y[sample], a[sample])
                - average_precision_score(y[sample], b[sample])
            )
        )
    return {
        "estimate": float(average_precision_score(y, a) - average_precision_score(y, b)),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "replicates": len(values),
    }


def development(repo: Path, runtime: Path) -> None:
    protocol = json.loads((repo / "configs/v6/V6_PROTOCOL.json").read_text())
    x_all, y_all, times_all, indices = load_data(runtime)
    fit = indices["FIT"]
    x_fit_raw = np.asarray(x_all[fit], dtype=np.float32)
    y_fit = np.asarray(y_all[fit], dtype=np.int8)
    mean, std = standardize_fit(x_fit_raw)
    x_fit = standardized(x_fit_raw, mean, std)
    model_root = runtime / "models/v6"
    score_root = runtime / "runs/v6/development_scores"
    model_root.mkdir(parents=True, exist_ok=True)
    score_root.mkdir(parents=True, exist_ok=True)
    np.savez(model_root / "standardizer.npz", mean=mean, std=std)

    logistic_started = time.perf_counter()
    logistic = LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED).fit(
        x_fit, y_fit
    )
    joblib.dump(logistic, model_root / "logistic_regression.joblib")
    logistic_training = {"seconds": time.perf_counter() - logistic_started, "trials": 1}

    x_val = np.asarray(x_all[indices["VALIDATION"]], dtype=np.float32)
    y_val = y_all[indices["VALIDATION"]]
    negative, positive = np.bincount(y_fit.astype(np.int64), minlength=2)
    configurations = [
        {"max_depth": 4, "eta": 0.10, "min_child_weight": 4},
        {"max_depth": 6, "eta": 0.08, "min_child_weight": 6},
        {"max_depth": 8, "eta": 0.06, "min_child_weight": 8},
    ]
    xgb_trials: list[dict[str, Any]] = []
    xgb_models: list[xgb.Booster] = []
    dfit = xgb.QuantileDMatrix(x_fit_raw, label=y_fit, max_bin=256)
    dval = xgb.QuantileDMatrix(x_val, label=y_val, ref=dfit, max_bin=256)
    for config in configurations:
        started = time.perf_counter()
        model = xgb.train(
            {
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "tree_method": "hist",
                "device": "cuda",
                "max_bin": 256,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "scale_pos_weight": float(negative / positive),
                "seed": SEED,
                **config,
            },
            dfit,
            num_boost_round=600,
            evals=[(dval, "validation")],
            early_stopping_rounds=50,
            verbose_eval=False,
        )
        score = model.predict(dval)
        xgb_trials.append(
            {
                "parameters": config,
                "best_iteration": model.best_iteration,
                "validation_ap": float(average_precision_score(y_val, score)),
                "seconds": time.perf_counter() - started,
            }
        )
        xgb_models.append(model)
    best_xgb = int(np.argmax([row["validation_ap"] for row in xgb_trials]))
    xgb_model = xgb_models[best_xgb]
    xgb_model.save_model(model_root / "xgboost_edge_cuda.ubj")

    architecture_rows: list[dict[str, Any]] = []
    for hidden_values in protocol["supervised"]["compact_architectures"]:
        hidden = (int(hidden_values[0]), int(hidden_values[1]))
        model, training = train_mlp(x_fit, y_fit, hidden, 6)
        score = predict_mlp(model, standardized(x_val, mean, std))
        architecture_rows.append(
            {
                "hidden": list(hidden),
                "validation_ap": float(average_precision_score(y_val, score)),
                **training,
            }
        )
    architecture_rows.sort(key=lambda row: (-row["validation_ap"], row["parameters"]))
    selected_hidden = tuple(architecture_rows[0]["hidden"])

    teacher_spec = json.loads((repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json").read_text())
    teacher_path = Path(teacher_spec["distillation_configuration"]["teacher_model_path"])
    teacher = xgb.Booster()
    teacher.load_model(teacher_path)
    x_full = np.load(runtime / "data/curated/v5/ieee_full_float32.npy", mmap_mode="r")
    teacher_fit = score_xgb(teacher, np.asarray(x_full[fit], dtype=np.float32))
    plain, plain_training = train_mlp(x_fit, y_fit, selected_hidden, 12)
    distilled, distilled_training = train_mlp(
        x_fit, y_fit, selected_hidden, 12, teacher=teacher_fit
    )
    plain_artifact = serialize_state(
        plain,
        model_root / "compact_mlp_plain.pt",
        {"hidden": selected_hidden, "mean": mean.tolist(), "std": std.tolist()},
    )
    distilled_artifact = serialize_state(
        distilled,
        model_root / "compact_mlp_distilled.pt",
        {"hidden": selected_hidden, "mean": mean.tolist(), "std": std.tolist()},
    )

    models: dict[str, Any] = {
        "logistic_regression": logistic,
        "xgboost_edge_cuda": xgb_model,
        "compact_mlp_plain": plain,
        "compact_mlp_distilled": distilled,
    }
    predictions: dict[str, dict[str, Any]] = {name: {} for name in models}
    role_scores: dict[str, dict[str, np.ndarray]] = {name: {} for name in models}
    for role in ROLES:
        role_x_raw = np.asarray(x_all[indices[role]], dtype=np.float32)
        role_x = standardized(role_x_raw, mean, std)
        for name, model in models.items():
            if name == "logistic_regression":
                scores = model.predict_proba(role_x)[:, 1]
            elif name == "xgboost_edge_cuda":
                scores = score_xgb(model, role_x_raw)
            else:
                scores = predict_mlp(model, role_x)
            role_scores[name][role] = scores
            predictions[name][role] = save_scores(score_root, name, role, scores)

    candidate_y = y_all[indices["CANDIDATE_SELECTION"]]
    candidate_times = times_all[indices["CANDIDATE_SELECTION"]]
    model_selection: list[dict[str, Any]] = []
    for name in models:
        scores = role_scores[name]["CANDIDATE_SELECTION"]
        decision = stable_budget(scores, 0.01)
        row = {"model": name, **metric_summary(candidate_y, scores, decision)}
        if name.startswith("compact"):
            row["parameter_count"] = sum(p.numel() for p in models[name].parameters())
            row["serialized_bytes"] = (
                plain_artifact["bytes"] if name.endswith("plain") else distilled_artifact["bytes"]
            )
        elif name == "logistic_regression":
            row["parameter_count"] = int(logistic.coef_.size + logistic.intercept_.size)
            row["serialized_bytes"] = (model_root / "logistic_regression.joblib").stat().st_size
        else:
            row["parameter_count"] = None
            row["serialized_bytes"] = (model_root / "xgboost_edge_cuda.ubj").stat().st_size
        model_selection.append(row)
    eligible = [
        row
        for row in model_selection
        if row["parameter_count"] is not None
        and row["parameter_count"] <= 100000
        and row["brier"]
        <= next(item["brier"] for item in model_selection if item["model"] == "logistic_regression")
        + 0.02
    ]
    eligible.sort(key=lambda row: (-row["average_precision"], row["serialized_bytes"]))
    supervised_candidate = eligible[0]["model"]

    pair = ap_interval_difference(
        candidate_y,
        role_scores["compact_mlp_distilled"]["CANDIDATE_SELECTION"],
        role_scores["compact_mlp_plain"]["CANDIDATE_SELECTION"],
        candidate_times,
    )
    compact_candidate = "compact_mlp_distilled" if pair["ci_low"] > 0 else "compact_mlp_plain"
    compact_model = models[compact_candidate]
    compact_reference = role_scores[compact_candidate]["CANDIDATE_SELECTION"]
    compact_decision = stable_budget(compact_reference, 0.01)
    variants: dict[str, CompactMLP] = {
        "fp32": copy.deepcopy(compact_model).cpu(),
        "weight_int8_fakequant": quantized_clone(compact_model, 8),
        "weight_int4_fakequant": quantized_clone(compact_model, 4),
        "unstructured_prune_50": pruned_clone(compact_model, 0.5),
        "structured_prune_25": pruned_clone(compact_model, 0.25, structured=True),
        "clustered_weight_8bit": clustered_clone(compact_model, 256),
    }
    variants["int8_plus_unstructured_prune_50"] = quantized_clone(
        variants["unstructured_prune_50"], 8
    )
    compression_rows: list[dict[str, Any]] = []
    x_candidate = standardized(
        np.asarray(x_all[indices["CANDIDATE_SELECTION"]], dtype=np.float32), mean, std
    )
    for name, model in variants.items():
        scores = predict_mlp(model, x_candidate, device="cpu")
        decision = stable_budget(scores, 0.01)
        artifact = serialize_state(
            model,
            model_root / "compression" / f"{name}.pt",
            {"source_variant": name, "hidden": selected_hidden},
        )
        compression_rows.append(
            {
                "variant": name,
                "status": "RUNNABLE_SOURCE",
                **metric_summary(candidate_y, scores, decision),
                **correlation_metrics(compact_reference, scores),
                "decision_flip_rate": float((decision != compact_decision).mean()),
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "serialized_bytes": artifact["bytes"],
                "artifact": artifact,
            }
        )
    fp16_model = copy.deepcopy(compact_model).half().cuda()
    fp16_scores = predict_mlp(fp16_model, x_candidate.astype(np.float16), device="cuda")
    compression_rows.append(
        {
            "variant": "fp16_cuda",
            "status": "RUNNABLE_SOURCE",
            **metric_summary(candidate_y, fp16_scores, stable_budget(fp16_scores, 0.01)),
            **correlation_metrics(compact_reference, fp16_scores),
            "decision_flip_rate": float(
                (stable_budget(fp16_scores, 0.01) != compact_decision).mean()
            ),
            "parameter_count": sum(p.numel() for p in fp16_model.parameters()),
            "serialized_bytes": state_bytes(fp16_model),
        }
    )
    compression_rows.append(
        {
            "variant": "dynamic_int8_cpu",
            "status": "NOT_SUPPORTED",
            "reason": (
                "PyTorch 2.14 removed the legacy eager dynamic-quantization path for this "
                "module; no silent substitute"
            ),
        }
    )
    valid_compression = [
        row
        for row in compression_rows
        if row["status"] == "RUNNABLE_SOURCE"
        and row["average_precision"] >= compression_rows[0]["average_precision"] - 0.002
    ]
    valid_compression.sort(key=lambda row: (row["serialized_bytes"], -row["average_precision"]))
    selected_compression = valid_compression[0]["variant"]

    policy_idx = indices["POLICY"]
    policy_y = y_all[policy_idx]
    supervised_policy = role_scores[supervised_candidate]["POLICY"]
    channel_a = stable_budget(supervised_policy, 0.01)
    legitimate_fit = np.flatnonzero(y_fit == 0)
    novelty_sample_order = np.random.default_rng(SEED).permutation(legitimate_fit)
    novelty_models: dict[str, Any] = {}
    novelty_fit_seconds: dict[str, float] = {}
    started = time.perf_counter()
    novelty_models["isolation_forest"] = IsolationForest(
        n_estimators=200, max_samples=20000, random_state=SEED, n_jobs=24
    ).fit(x_fit[novelty_sample_order])
    novelty_fit_seconds["isolation_forest"] = time.perf_counter() - started
    started = time.perf_counter()
    novelty_models["local_outlier_factor"] = LocalOutlierFactor(
        n_neighbors=35, novelty=True, n_jobs=24
    ).fit(x_fit[novelty_sample_order[:50000]])
    novelty_fit_seconds["local_outlier_factor"] = time.perf_counter() - started
    started = time.perf_counter()
    novelty_models["one_class_svm"] = OneClassSVM(nu=0.01, gamma="scale").fit(
        x_fit[novelty_sample_order[:20000]]
    )
    novelty_fit_seconds["one_class_svm"] = time.perf_counter() - started
    autoencoder, auto_training = train_autoencoder(x_fit[novelty_sample_order])
    novelty_models["compact_autoencoder"] = autoencoder
    novelty_fit_seconds["compact_autoencoder"] = auto_training["seconds"]
    for name, model in novelty_models.items():
        if name == "compact_autoencoder":
            serialize_state(
                model, model_root / "novelty" / f"{name}.pt", {"architecture": [14, 8, 4, 8, 14]}
            )
        else:
            path = model_root / "novelty" / f"{name}.joblib"
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, path)
    x_policy = standardized(np.asarray(x_all[policy_idx], dtype=np.float32), mean, std)
    novelty_policy: dict[str, np.ndarray] = {}
    novelty_selection: list[dict[str, Any]] = []
    false_negative = (policy_y == 1) & ~channel_a
    for name, model in novelty_models.items():
        scores = (
            score_autoencoder(model, x_policy)
            if name == "compact_autoencoder"
            else -np.asarray(model.score_samples(x_policy))
        )
        novelty_policy[name] = scores
        selected = stable_budget(scores, 0.005, eligible=~channel_a)
        recovered = int((selected & false_negative).sum())
        novelty_selection.append(
            {
                "model": name,
                "fit_seconds": novelty_fit_seconds[name],
                "recovered_false_negatives": recovered,
                "incremental_reviews": int(selected.sum()),
                "recovered_per_1000_reviews": 1000.0 * recovered / max(1, int(selected.sum())),
                "additional_legitimate_reviews": int((selected & (policy_y == 0)).sum()),
            }
        )
        save_scores(score_root, f"novelty_{name}", "POLICY", scores)
    novelty_selection.sort(key=lambda row: (-row["recovered_per_1000_reviews"], row["fit_seconds"]))
    selected_novelty = novelty_selection[0]["model"]

    policy = {
        "supervised_candidate": supervised_candidate,
        "compact_candidate": compact_candidate,
        "selected_source_compression": selected_compression,
        "novelty_candidate": selected_novelty,
        "channel_a_budget": 0.01,
        "channel_b_budget": 0.005,
    }
    write_json(model_root / "policy.json", policy)
    evidence = {
        "protocol_id": protocol["protocol_id"],
        "evidence_class": EVIDENCE_CLASS,
        "stage": "DEVELOPMENT_ONLY_NO_CANONICAL_READOUT",
        "cuda": {
            "available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0),
            "bf16": torch.cuda.is_bf16_supported(),
        },
        "standardizer": {
            "path": str(model_root / "standardizer.npz"),
            "sha256": sha256_file(model_root / "standardizer.npz"),
        },
        "training": {
            "logistic": logistic_training,
            "xgboost_trials": xgb_trials,
            "selected_xgboost_trial": best_xgb,
            "architecture_search": architecture_rows,
            "selected_hidden": selected_hidden,
            "plain": plain_training,
            "distilled": distilled_training,
            "teacher_path": str(teacher_path),
            "teacher_sha256": sha256_file(teacher_path),
            "matched_pair": True,
        },
        "artifacts": {
            "logistic": {
                "path": str(model_root / "logistic_regression.joblib"),
                "sha256": sha256_file(model_root / "logistic_regression.joblib"),
            },
            "xgboost": {
                "path": str(model_root / "xgboost_edge_cuda.ubj"),
                "sha256": sha256_file(model_root / "xgboost_edge_cuda.ubj"),
            },
            "plain": plain_artifact,
            "distilled": distilled_artifact,
        },
        "predictions": predictions,
        "model_selection": model_selection,
        "distillation_paired_interval": pair,
        "compression_frontier": compression_rows,
        "novelty_selection": novelty_selection,
        "frozen_policy_selection": policy,
    }
    write_json(repo / "artifacts/v6/DEVELOPMENT_RESULTS.json", evidence)


def load_mlp(path: Path) -> CompactMLP:
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    hidden = tuple(bundle["metadata"]["hidden"])
    model = CompactMLP(14, hidden)
    model.load_state_dict(bundle["state_dict"])
    return model


def canonical(repo: Path, runtime: Path) -> None:
    freeze_path = repo / "configs/v6/V6_FREEZE_B.json"
    if not freeze_path.is_file():
        raise RuntimeError("Freeze B required before canonical readout")
    freeze = json.loads(freeze_path.read_text())
    x_all, y_all, times_all, indices = load_data(runtime)
    locked = indices["LOCKED_FUTURE_V5"]
    x_raw = np.asarray(x_all[locked], dtype=np.float32)
    y = y_all[locked]
    times = times_all[locked]
    amount = x_raw[:, 0].astype(float)
    model_root = runtime / "models/v6"
    score_root = runtime / "runs/v6/locked_scores"
    scaler = np.load(model_root / "standardizer.npz")
    x = standardized(x_raw, scaler["mean"], scaler["std"])
    logistic = joblib.load(model_root / "logistic_regression.joblib")
    booster = xgb.Booster()
    booster.load_model(model_root / "xgboost_edge_cuda.ubj")
    plain = load_mlp(model_root / "compact_mlp_plain.pt")
    distilled = load_mlp(model_root / "compact_mlp_distilled.pt")
    scores = {
        "logistic_regression": logistic.predict_proba(x)[:, 1],
        "xgboost_edge_cuda": score_xgb(booster, x_raw),
        "compact_mlp_plain": predict_mlp(plain, x),
        "compact_mlp_distilled": predict_mlp(distilled, x),
    }
    results: dict[str, Any] = {}
    prediction_records: dict[str, Any] = {}
    for name, values in scores.items():
        decision = stable_budget(values, 0.01)
        prediction_records[name] = save_scores(score_root, name, "LOCKED_FUTURE_V5", values)
        results[name] = {
            **metric_summary(y, values, decision),
            "ap_uncertainty": block_bootstrap(y, values, times, average_precision_score),
            "amount_weighted_descriptive_capture": float(
                amount[decision & (y == 1)].sum() / amount[y == 1].sum()
            ),
        }
    supervised_name = freeze["deployment_candidate"]
    supervised_score = scores[supervised_name]
    channel_a = stable_budget(supervised_score, 0.01)
    novelty_name = freeze["novelty_candidate"]
    if novelty_name == "compact_autoencoder":
        novelty_model = load_mlp(model_root / "novelty/compact_autoencoder.pt")
        novelty_score = score_autoencoder(novelty_model, x)
    else:
        novelty_model = joblib.load(model_root / "novelty" / f"{novelty_name}.joblib")
        novelty_score = -np.asarray(novelty_model.score_samples(x))
    novelty_record = save_scores(
        score_root, f"novelty_{novelty_name}", "LOCKED_FUTURE_V5", novelty_score
    )
    false_negative = (y == 1) & ~channel_a
    novelty_rows = []
    for budget in (0.001, 0.0025, 0.005, 0.01):
        channel_b = stable_budget(novelty_score, budget, eligible=~channel_a)
        recovered = int((channel_b & false_negative).sum())
        legitimate_reviews = int((channel_b & (y == 0)).sum())
        combined = channel_a | channel_b
        novelty_rows.append(
            {
                "budget": budget,
                "supervised_false_negatives": int(false_negative.sum()),
                "recovered_labeled_fraud": recovered,
                "fn_recovery_fraction": recovered / max(1, int(false_negative.sum())),
                "additional_legitimate_reviews": legitimate_reviews,
                "additional_legitimate_friction": legitimate_reviews / int((y == 0).sum()),
                "fraud_recovered_per_1000_incremental_reviews": 1000.0
                * recovered
                / max(1, int(channel_b.sum())),
                "transaction_amount_descriptively_recovered": float(
                    amount[channel_b & (y == 1)].sum()
                ),
                "overlap_with_supervised_queue": 0,
                "total_labeled_fraud_capture": float(combined[y == 1].mean()),
                "review_precision": float(y[combined].mean()),
                "queue_size": int(combined.sum()),
            }
        )
    compression_rows = []
    development_results = json.loads((repo / "artifacts/v6/DEVELOPMENT_RESULTS.json").read_text())
    reference_name = freeze["compact_candidate"]
    reference_score = scores[reference_name]
    reference_decision = stable_budget(reference_score, 0.01)
    for record in development_results["compression_frontier"]:
        name = record["variant"]
        if record["status"] != "RUNNABLE_SOURCE":
            compression_rows.append(
                {"variant": name, "status": record["status"], "reason": record.get("reason")}
            )
            continue
        if name == "fp16_cuda":
            model = load_mlp(model_root / f"{reference_name}.pt").half().cuda()
            values = predict_mlp(model, x.astype(np.float16), device="cuda")
        else:
            model = load_mlp(model_root / "compression" / f"{name}.pt")
            values = predict_mlp(model, x, device="cpu")
        decision = stable_budget(values, 0.01)
        compression_rows.append(
            {
                "variant": name,
                "status": "RUNNABLE_SOURCE",
                **metric_summary(y, values, decision),
                **correlation_metrics(reference_score, values),
                "decision_flip_rate": float((decision != reference_decision).mean()),
                "serialized_bytes": record["serialized_bytes"],
            }
        )
    paired = ap_interval_difference(
        y, scores["compact_mlp_distilled"], scores["compact_mlp_plain"], times
    )
    output = {
        "protocol_id": freeze["protocol_id"],
        "freeze_b_sha256": sha256_file(freeze_path),
        "evidence_class": EVIDENCE_CLASS,
        "role": "LOCKED_FUTURE_V5",
        "rows": len(y),
        "locked_readout_count": 1,
        "deployment_candidate": supervised_name,
        "compact_candidate": reference_name,
        "results": results,
        "distillation_paired_interval": paired,
        "distillation_decision": "SUPPORTED_DISTILLATION_ADVANTAGE"
        if paired["ci_low"] > 0
        else "INCONCLUSIVE_DISTILLATION",
        "novelty_candidate": novelty_name,
        "novelty_prediction": novelty_record,
        "novelty_fn_recovery": novelty_rows,
        "source_compression": compression_rows,
        "predictions": prediction_records,
        "amount_semantics": "DESCRIPTIVE_MAGNITUDE_NOT_CURRENCY_OR_LOSS",
    }
    write_json(repo / "artifacts/v6/CANONICAL_RESULTS.json", output)
    pd.DataFrame(novelty_rows).to_parquet(
        repo / "artifacts/v6/novelty_fn_recovery.parquet", index=False
    )
    pd.DataFrame(compression_rows).to_parquet(
        repo / "artifacts/v6/source_compression_locked.parquet", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("development", "canonical"), required=True)
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    if args.stage == "development":
        development(repo, runtime)
    else:
        canonical(repo, runtime)


if __name__ == "__main__":
    main()
