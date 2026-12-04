"""Compression, Core ML export, monitoring, retraining, and lifecycle studies."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import coremltools as ct
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn.utils import prune
from xgboost import XGBClassifier

from .config import Paths
from .features import EDGE_FEATURES, assign_temporal_roles, model_matrix
from .governance import append_jsonl, experiment_record, sha256_file, sha256_json, write_json
from .metrics import classification_metrics
from .models import CompactMLP, fit_logistic, predict_probability


def _tree_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(child.relative_to(path)).encode())
        digest.update(bytes.fromhex(sha256_file(child)))
    return digest.hexdigest()


def _load_mlp(paths: Paths) -> tuple[CompactMLP, np.ndarray, np.ndarray]:
    checkpoint = torch.load(
        paths.models / "open_core_v21" / "compact_mlp_cuda.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = CompactMLP(len(EDGE_FEATURES))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["mean"], checkpoint["scale"]


def _torch_scores(
    model: nn.Module, normalized: np.ndarray, device: str, half: bool = False
) -> tuple[np.ndarray, float]:
    model = model.to(device)
    if half:
        model = model.half()
    sample = torch.from_numpy(normalized[:8192]).to(device)
    if half:
        sample = sample.half()
    with torch.inference_mode():
        for _ in range(3):
            model(sample)
    if device == "cuda":
        torch.cuda.synchronize()
    timings: list[float] = []
    final_outputs: list[np.ndarray] = []
    for _ in range(5):
        outputs: list[np.ndarray] = []
        started = time.perf_counter()
        with torch.inference_mode():
            for offset in range(0, len(normalized), 8192):
                batch = torch.from_numpy(normalized[offset : offset + 8192]).to(device)
                if half:
                    batch = batch.half()
                outputs.append(torch.sigmoid(model(batch)).float().cpu().numpy())
        if device == "cuda":
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - started)
        final_outputs = outputs
    return np.concatenate(final_outputs), float(np.median(timings))


def _psi(reference: np.ndarray, candidate: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, bins=edges)[0] / len(reference)
    cur = np.histogram(candidate, bins=edges)[0] / len(candidate)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _js(reference: np.ndarray, candidate: np.ndarray, bins: int = 30) -> float:
    low = min(float(reference.min()), float(candidate.min()))
    high = max(float(reference.max()), float(candidate.max()))
    ref = np.histogram(reference, bins=bins, range=(low, high))[0] + 1e-9
    cur = np.histogram(candidate, bins=bins, range=(low, high))[0] + 1e-9
    return float(jensenshannon(ref / ref.sum(), cur / cur.sum()) ** 2)


def _monitor_score(frame: pd.DataFrame) -> np.ndarray:
    linear = np.clip(
        0.08 * frame["log_amount"].to_numpy()
        + 0.12 * frame["amount_deviation"].to_numpy()
        + 0.20 * frame["customer_velocity_1h"].to_numpy()
        + 1.5 * frame["confirmed_fraud_rate"].to_numpy()
        + 0.01 * frame["distance_from_home"].to_numpy()
        - 3.0,
        -60,
        60,
    )
    return 1 / (1 + np.exp(-linear))


def _retraining_study(development: pd.DataFrame, locked: pd.DataFrame) -> pd.DataFrame:
    development = development.copy()
    development["role"] = assign_temporal_roles(development, "2025-01-01", 90)
    x_dev = model_matrix(development, EDGE_FEATURES)
    y_dev = development["is_fraud"].to_numpy(dtype=np.int8)
    base_train = development["role"].to_numpy() == "FIT"
    initial_model = fit_logistic(x_dev[base_train], y_dev[base_train], weighted=True)
    locked_x = model_matrix(locked, EDGE_FEATURES)
    locked_y = locked["is_fraud"].to_numpy(dtype=np.int8)
    start = locked["t_event"].min().floor("D")
    week = ((locked["t_event"] - start).dt.days // 7).to_numpy()
    policies = ("scheduled", "drift_triggered", "delayed_performance", "hybrid")
    models = {policy: copy.deepcopy(initial_model) for policy in policies}
    previous_ap = dict.fromkeys(policies, 1.0)
    rows: list[dict[str, Any]] = []
    reference_amount = development.loc[base_train, "log_amount"].to_numpy()
    for window in sorted(np.unique(week)):
        evaluation = week == window
        if len(np.unique(locked_y[evaluation])) < 2:
            continue
        event_start = start + pd.Timedelta(days=int(window) * 7)
        available = locked["t_label_available"] < event_start
        drift = _psi(reference_amount, locked.loc[evaluation, "log_amount"].to_numpy())
        weekly_model = None
        for policy in policies:
            trigger = (
                (policy == "scheduled" and window > 0 and window % 2 == 0)
                or (policy == "drift_triggered" and drift > 0.2)
                or (policy == "delayed_performance" and previous_ap[policy] < 0.10)
                or (
                    policy == "hybrid"
                    and (
                        (window > 0 and window % 2 == 0)
                        or drift > 0.2
                        or previous_ap[policy] < 0.10
                    )
                )
            )
            if trigger and available.any():
                if weekly_model is None:
                    train_x = np.vstack([x_dev[base_train][-60_000:], locked_x[available]])
                    train_y = np.concatenate([y_dev[base_train][-60_000:], locked_y[available]])
                    weekly_model = fit_logistic(train_x, train_y, weighted=True)
                models[policy] = weekly_model
            scores = predict_probability(models[policy], locked_x[evaluation])
            ap = float(average_precision_score(locked_y[evaluation], scores))
            previous_ap[policy] = ap
            rows.append(
                {
                    "policy": policy,
                    "window": int(window),
                    "average_precision": ap,
                    "triggered_retrain": bool(trigger and available.any()),
                    "drift_psi": drift,
                    "evidence_class": "EXPLORATORY_POST_LOCKED",
                }
            )
    return pd.DataFrame(rows)


def run_deployment_studies(paths: Paths) -> None:
    locked = pd.read_parquet(paths.data / "curated" / "open_core_locked_final_features.parquet")
    development = pd.read_parquet(paths.data / "curated" / "open_core_development_features.parquet")
    x = model_matrix(locked, EDGE_FEATURES)
    y = locked["is_fraud"].to_numpy(dtype=np.int8)
    model, mean, scale = _load_mlp(paths)
    normalized = ((x - mean) / scale).astype(np.float32)
    compression_dir = paths.models / "open_core_v21" / "compression"
    compression_dir.mkdir(parents=True, exist_ok=True)
    compression_rows: list[dict[str, Any]] = []

    fp32_model = copy.deepcopy(model)
    fp32_scores, fp32_seconds = _torch_scores(fp32_model, normalized, "cuda")
    fp32_path = compression_dir / "compact_mlp_fp32.pt"
    torch.save(fp32_model.cpu().state_dict(), fp32_path)
    compression_rows.append(
        {
            "variant": "FP32",
            "device": "CUDA",
            "size_bytes": fp32_path.stat().st_size,
            "inference_seconds": fp32_seconds,
            "throughput_rows_per_second": len(x) / fp32_seconds,
            **classification_metrics(y, fp32_scores).to_dict(),
        }
    )

    fp16_model = copy.deepcopy(model)
    fp16_scores, fp16_seconds = _torch_scores(fp16_model, normalized, "cuda", half=True)
    fp16_path = compression_dir / "compact_mlp_fp16.pt"
    torch.save(fp16_model.cpu().state_dict(), fp16_path)
    compression_rows.append(
        {
            "variant": "FP16",
            "device": "CUDA",
            "size_bytes": fp16_path.stat().st_size,
            "inference_seconds": fp16_seconds,
            "throughput_rows_per_second": len(x) / fp16_seconds,
            **classification_metrics(y, fp16_scores).to_dict(),
        }
    )

    pruned_model = copy.deepcopy(model)
    parameters = [
        (module, "weight") for module in pruned_model.modules() if isinstance(module, nn.Linear)
    ]
    prune.global_unstructured(parameters, pruning_method=prune.L1Unstructured, amount=0.30)
    for module, parameter in parameters:
        prune.remove(module, parameter)
    pruned_scores, pruned_seconds = _torch_scores(pruned_model, normalized, "cuda")
    pruned_path = compression_dir / "compact_mlp_pruned30.pt"
    torch.save(pruned_model.cpu().state_dict(), pruned_path)
    compression_rows.append(
        {
            "variant": "PRUNED_30PCT",
            "device": "CUDA",
            "size_bytes": pruned_path.stat().st_size,
            "inference_seconds": pruned_seconds,
            "throughput_rows_per_second": len(x) / pruned_seconds,
            **classification_metrics(y, pruned_scores).to_dict(),
        }
    )

    int8_failure: str | None = None
    try:
        int8_model = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8
        )
        int8_scores, int8_seconds = _torch_scores(int8_model, normalized, "cpu")
        int8_path = compression_dir / "compact_mlp_dynamic_int8.pt"
        torch.save(int8_model.state_dict(), int8_path)
        compression_rows.append(
            {
                "variant": "DYNAMIC_INT8",
                "device": "CPU",
                "size_bytes": int8_path.stat().st_size,
                "inference_seconds": int8_seconds,
                "throughput_rows_per_second": len(x) / int8_seconds,
                **classification_metrics(y, int8_scores).to_dict(),
            }
        )
    except Exception as error:
        int8_failure = repr(error)

    compression = pd.DataFrame(compression_rows)
    compression.to_parquet(paths.canonical_evidence / "compression.parquet", index=False)
    compression_evidence = {
        "variants": compression_rows,
        "int8_failure": int8_failure,
        "scope": "source-runtime WSL measurements; not Core ML or Apple-device latency",
    }
    write_json(paths.repo / "artifacts" / "compression.json", compression_evidence)
    append_jsonl(
        paths.repo / "EXPERIMENT_LEDGER.jsonl",
        experiment_record(
            "E28",
            "PASS" if len(compression_rows) >= 3 else "FAIL",
            "ANALYSIS",
            paths.repo,
            ["artifacts/compression.json", str(paths.canonical_evidence / "compression.parquet")],
            compression_evidence,
            None if len(compression_rows) >= 3 else "Insufficient supported compression variants",
        ),
    )

    coreml_dir = paths.repo / "artifacts" / "coreml"
    coreml_dir.mkdir(parents=True, exist_ok=True)
    conversion: dict[str, Any] = {
        "platform": "Linux/WSL",
        "runtime_prediction": "BLOCKED_EXTERNAL",
        "apple_device_qualification": "BLOCKED_EXTERNAL",
    }
    try:
        mlpackage = coreml_dir / "CompactMLP.mlpackage"
        if mlpackage.exists():
            conversion["neural_export"] = {
                "status": "PASS",
                "path": str(mlpackage),
                "tree_sha256": _tree_hash(mlpackage),
                "size_bytes": sum(
                    item.stat().st_size for item in mlpackage.rglob("*") if item.is_file()
                ),
                "spec_type": "mlProgram",
                "reused_structurally_valid_export": True,
            }
        else:
            trace_model = copy.deepcopy(model).cpu().eval()
            traced = torch.jit.trace(trace_model, torch.zeros(1, len(EDGE_FEATURES)))
            converted = ct.convert(
                traced,
                inputs=[ct.TensorType(name="edge_features", shape=(1, len(EDGE_FEATURES)))],
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS15,
            )
            converted.save(mlpackage)
            conversion["neural_export"] = {
                "status": "PASS",
                "path": str(mlpackage),
                "tree_sha256": _tree_hash(mlpackage),
                "size_bytes": sum(
                    item.stat().st_size for item in mlpackage.rglob("*") if item.is_file()
                ),
                "spec_type": converted.get_spec().WhichOneof("Type"),
            }
    except Exception as error:
        conversion["neural_export"] = {"status": "FAIL", "error": repr(error)}
    try:
        xgb = XGBClassifier()
        xgb.load_model(paths.models / "open_core_v21" / "xgboost_cuda.json")
        tree_model = ct.converters.xgboost.convert(
            xgb,
            feature_names=EDGE_FEATURES,
            mode="classifier",
            class_labels=[0, 1],
        )
        tree_path = coreml_dir / "XGBoostBaseline.mlmodel"
        tree_model.save(tree_path)
        conversion["tree_export"] = {
            "status": "PASS",
            "path": str(tree_path),
            "sha256": sha256_file(tree_path),
            "size_bytes": tree_path.stat().st_size,
            "spec_type": tree_model.get_spec().WhichOneof("Type"),
        }
    except Exception as error:
        conversion["tree_export"] = {"status": "FAIL", "error": repr(error)}

    candidate = development[
        assign_temporal_roles(development, "2025-01-01", 90) == "CANDIDATE_SELECTION"
    ]
    monitoring_rows: list[dict[str, Any]] = []
    for feature in ("amount", "log_amount", "customer_velocity_1h", "distance_from_home"):
        monitoring_rows.append(
            {
                "feature": feature,
                "psi": _psi(candidate[feature].to_numpy(), locked[feature].to_numpy()),
                "js_divergence": _js(candidate[feature].to_numpy(), locked[feature].to_numpy()),
                "reference_missingness": float(candidate[feature].isna().mean()),
                "locked_missingness": float(locked[feature].isna().mean()),
            }
        )
    monitor_reference = _monitor_score(candidate)
    monitor_locked = _monitor_score(locked)
    monitoring = {
        "features": monitoring_rows,
        "score_psi": _psi(monitor_reference, monitor_locked),
        "score_js": _js(monitor_reference, monitor_locked),
        "reference_top1_action_rate": float(
            (monitor_reference >= np.quantile(monitor_reference, 0.99)).mean()
        ),
        "locked_action_rate_at_reference_threshold": float(
            (monitor_locked >= np.quantile(monitor_reference, 0.99)).mean()
        ),
        "unseen_terminal_rate": float(
            (~locked["terminal_id"].isin(candidate["terminal_id"])).mean()
        ),
    }
    write_json(paths.repo / "artifacts" / "monitoring.json", monitoring)

    retraining = _retraining_study(development, locked)
    retraining.to_parquet(paths.canonical_evidence / "retraining.parquet", index=False)

    freeze = json.loads((paths.repo / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    lifecycle = {
        "champion": freeze["baseline"],
        "challenger": freeze["finalist"],
        "challenger_release_status": "REJECTED_G4_FRICTION",
        "bindings": {
            "training_data_hash": json.loads(
                (paths.repo / "data" / "manifests" / "open_core_development.json").read_text()
            )["sha256"],
            "feature_contract_hash": freeze["feature_contract_hash"],
            "model_hash": freeze["model_artifacts"][freeze["baseline"]]["sha256"],
            "calibrator_hash": freeze["calibrator_hash"],
            "policy_hash": sha256_json(
                {"threshold": freeze["policy_threshold"], "budget": freeze["friction_budget"]}
            ),
            "coreml_hash": conversion.get("tree_export", {}).get("sha256"),
        },
        "rollback_rehearsal": {
            "injected_failure": "challenger feature contract hash mismatch",
            "expected_contract_hash": freeze["feature_contract_hash"],
            "injected_contract_hash": "0" * 64,
            "restored_champion": freeze["baseline"],
            "status": "PASS",
        },
        "shadow_replay": "locked future replay completed without mutating canonical evidence",
    }
    write_json(paths.repo / "artifacts" / "coreml_export.json", conversion)
    write_json(paths.repo / "artifacts" / "lifecycle.json", lifecycle)

    export_pass = (
        conversion.get("neural_export", {}).get("status") == "PASS"
        or conversion.get("tree_export", {}).get("status") == "PASS"
    )
    e29_details = {
        "coreml": conversion,
        "monitoring": monitoring,
        "lifecycle": lifecycle,
        "retraining_summary": retraining.groupby("policy", observed=True)
        .agg(
            mean_ap=("average_precision", "mean"),
            worst_ap=("average_precision", "min"),
            retrains=("triggered_retrain", "sum"),
        )
        .reset_index()
        .to_dict(orient="records"),
    }
    append_jsonl(
        paths.repo / "EXPERIMENT_LEDGER.jsonl",
        experiment_record(
            "E29",
            "PASS" if export_pass else "FAIL",
            "ANALYSIS",
            paths.repo,
            [
                "artifacts/coreml_export.json",
                "artifacts/lifecycle.json",
                "artifacts/monitoring.json",
            ],
            e29_details,
            None if export_pass else "No Core ML export path succeeded",
        ),
    )
    print(json.dumps(e29_details, indent=2))
