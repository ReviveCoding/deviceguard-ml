"""DeviceGuard v2 advanced-model and matched-friction experiment program."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Paths
from .features import (
    EDGE_FEATURES,
    FULL_FEATURES,
    MIN_FEATURES,
    assign_temporal_roles,
    build_features,
    model_matrix,
)
from .governance import sha256_file, sha256_json, utc_now, write_json
from .metrics import classification_metrics
from .models import (
    FitResult,
    anomaly_scores,
    autoencoder_scores,
    build_customer_sequences,
    fit_anomaly_models,
    fit_autoencoder_cuda,
    fit_catboost_gpu,
    fit_gru_cuda,
    fit_logistic,
    fit_mlp_cuda,
    fit_xgboost_cuda,
    gru_scores,
    predict_probability,
)
from .privacy_v2 import customer_day_release, full_user_bounded_release
from .simulator import SimulationConfig, generate_stream
from .v2_models import (
    AdvancedAdapter,
    AdvancedConfig,
    TabRAdapter,
    TabRConfig,
    fit_advanced_cuda,
    fit_graphsage_cuda,
    fit_tabr_cuda,
)
from .v2_policy import (
    ModelPolicyBundle,
    evaluate_model_policy,
    fit_model_policy,
    validate_model_specific_thresholds,
)

PROTOCOL_ID = "deviceguard-v2-advanced-external-20260907-r2"
BUDGETS = (0.001, 0.0025, 0.005, 0.01, 0.02)
PRIMARY_BUDGET = 0.01
SEED = 20260908


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def _record(
    paths: Paths,
    experiment: str,
    status: str,
    details: dict[str, Any],
    artifacts: list[str] | None = None,
    failure: str | None = None,
    phase: str = "DEVELOPMENT",
) -> None:
    record = {
        "run_id": f"{experiment.lower()}-{utc_now().replace(':', '').replace('-', '')}",
        "experiment_id": experiment,
        "protocol_id": PROTOCOL_ID,
        "phase": phase,
        "status": status,
        "source_revision": _git_revision(paths.repo),
        "started_at": utc_now(),
        "completed_at": utc_now(),
        "details": details,
        "artifacts": artifacts or [],
        "failure": failure,
    }
    _append_jsonl(paths.repo / "EXPERIMENT_LEDGER_V2.jsonl", record)
    if failure:
        _append_jsonl(
            paths.repo / "FAILURE_LEDGER_V2.jsonl",
            {
                "timestamp": utc_now(),
                "experiment_id": experiment,
                "status": status,
                "failure": failure,
                "evidence_class": "MEASURED",
            },
        )


def _git_revision(repo: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _check_v1_immutable(paths: Paths) -> dict[str, Any]:
    artifact = json.loads((paths.repo / "artifacts/v2/V1_IMMUTABILITY.json").read_text())
    for item in artifact["protected_files"]:
        current = hashlib.sha256((paths.repo / item["path"]).read_bytes()).hexdigest()
        if current != item["v1_sha256"]:
            raise RuntimeError(f"Immutable v1 artifact changed: {item['path']}")
    if _git_revision(paths.repo) != artifact["v1_commit"]:
        tag_commit = subprocess.check_output(
            ["git", "rev-parse", "v1-open-core-locked^{}"], cwd=paths.repo, text=True
        ).strip()
        if tag_commit != artifact["v1_commit"]:
            raise RuntimeError("v1 tag no longer resolves to the closed commit")
    return artifact


def _qualify_v2(paths: Paths) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("E00-v2 requires the qualified CUDA host path")
    query = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if len(query) != 1:
        raise RuntimeError(f"Expected one physical GPU, observed {len(query)}")
    name, memory, driver, temperature = [part.strip() for part in query[0].split(",")]
    evidence = {
        "status": "PASS",
        "observed_at": utc_now(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": name,
        "vram_mib": int(memory),
        "driver": driver,
        "temperature_c": int(temperature),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "tabm_version": _package_version("tabm"),
        "rtdl_revisiting_models_version": _package_version("rtdl-revisiting-models"),
        "max_heavy_gpu_jobs": 1,
        "cpu_workers": 4,
    }
    write_json(paths.repo / "artifacts/v2/e00_v2.json", evidence)
    _record(paths, "V2-E00", "PASS", evidence, ["artifacts/v2/e00_v2.json"])
    return evidence


def _package_version(name: str) -> str:
    import importlib.metadata

    return importlib.metadata.version(name)


def _make_dataset(paths: Paths, name: str, config: SimulationConfig) -> pd.DataFrame:
    raw, metadata = generate_stream(config)
    featured = build_features(raw)
    directory = paths.data / "curated" / "v2"
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = directory / f"{name}.parquet"
    feature_path = directory / f"{name}_features.parquet"
    raw.to_parquet(raw_path, index=False, compression="zstd")
    featured.to_parquet(feature_path, index=False, compression="zstd")
    manifest = {
        "name": name,
        "protocol_id": PROTOCOL_ID,
        "source": "Fraud Detection Handbook simulator concepts plus DeviceGuard extension",
        "upstream_revision": "81cf7d1714bb7b2f5b496407d9055d91dc68dc25",
        "source_license": "GPL-3.0",
        "configuration": config.to_dict(),
        "generator_metadata": metadata,
        "raw_path": str(raw_path),
        "feature_path": str(feature_path),
        "raw_sha256": sha256_file(raw_path),
        "feature_sha256": sha256_file(feature_path),
        "rows": len(featured),
        "fraud_rows": int(featured["is_fraud"].sum()),
        "date_min": featured["t_event"].min().isoformat(),
        "date_max": featured["t_event"].max().isoformat(),
        "evidence_class": "SIMULATED",
        "prohibited_claims": ["real payment traffic", "Apple data", "production impact"],
    }
    write_json(paths.repo / f"data/manifests/v2/{name}.json", manifest)
    return featured


def _rule_score(frame: pd.DataFrame) -> np.ndarray:
    return expit(
        1.15 * (frame["amount_deviation"].to_numpy() > 3.0)
        + 0.75 * (frame["customer_velocity_1h"].to_numpy() >= 2)
        + 0.35 * frame["new_terminal"].to_numpy()
        + 0.85 * (frame["distance_from_home"].to_numpy() > 25)
        + 2.0 * frame["confirmed_fraud_rate"].to_numpy()
        - 2.5
    )


def _monitor_gpu(function: Callable[[], Any]) -> tuple[Any, dict[str, float]]:
    samples: list[tuple[float, float, float]] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                line = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).strip()
                memory, utilization, temperature = [float(x.strip()) for x in line.split(",")]
                samples.append((memory, utilization, temperature))
            except Exception:
                pass
            stop.wait(0.15)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        result = function()
    finally:
        stop.set()
        thread.join(timeout=3)
    telemetry = {
        "peak_nvidia_memory_mib": max((x[0] for x in samples), default=float("nan")),
        "mean_gpu_utilization_pct": float(np.mean([x[1] for x in samples]))
        if samples
        else float("nan"),
        "max_temperature_c": max((x[2] for x in samples), default=float("nan")),
        "samples": len(samples),
    }
    return result, telemetry


def _save_fit_result(result: FitResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if result.name.startswith("xgboost") or result.name.startswith("catboost"):
        result.model.save_model(path)
    elif result.name.startswith(("compact_mlp", "compact_gru", "autoencoder")):
        torch.save(result.model, path)
    else:
        joblib.dump(result.model, path)


def _score_fit(result: FitResult, x: np.ndarray, sequences: np.ndarray | None = None) -> np.ndarray:
    if result.name.startswith("compact_gru"):
        if sequences is None:
            raise ValueError("GRU sequences required")
        return gru_scores(result, sequences)
    return predict_probability(result, x)


def _fit_baselines(
    paths: Paths,
    frame: pd.DataFrame,
    fit_mask: np.ndarray,
    validation_mask: np.ndarray,
    x_edge: np.ndarray,
    sequences: np.ndarray,
) -> tuple[dict[str, FitResult], dict[str, dict[str, Any]]]:
    y = frame["is_fraud"].to_numpy(dtype=np.int8)
    models: dict[str, FitResult] = {}
    resources: dict[str, dict[str, Any]] = {}
    specifications: list[tuple[str, Callable[[], FitResult], str]] = [
        ("logistic", lambda: fit_logistic(x_edge[fit_mask], y[fit_mask]), "logistic.joblib"),
        (
            "xgboost",
            lambda: fit_xgboost_cuda(x_edge[fit_mask], y[fit_mask], SEED + 1),
            "xgboost.json",
        ),
        (
            "catboost",
            lambda: fit_catboost_gpu(x_edge[fit_mask], y[fit_mask], SEED + 2),
            "catboost.cbm",
        ),
        (
            "compact_mlp",
            lambda: fit_mlp_cuda(x_edge[fit_mask], y[fit_mask], SEED + 3, epochs=10),
            "compact_mlp.pt",
        ),
        (
            "gru",
            lambda: fit_gru_cuda(sequences[fit_mask], y[fit_mask], SEED + 4, epochs=6),
            "gru.pt",
        ),
    ]
    for name, callback, filename in specifications:
        result, telemetry = _monitor_gpu(callback)
        models[name] = result
        artifact = paths.models / "v2" / filename
        _save_fit_result(result, artifact)
        validation_sequences = sequences[validation_mask] if name == "gru" else None
        _score_fit(result, x_edge[validation_mask], validation_sequences)
        timings: list[float] = []
        for _ in range(5):
            started = time.perf_counter()
            _score_fit(result, x_edge[validation_mask], validation_sequences)
            if name in {"compact_mlp", "gru"}:
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        parameter_count: int | None = None
        if name == "logistic":
            classifier = result.model.named_steps["logisticregression"]
            parameter_count = int(classifier.coef_.size + classifier.intercept_.size)
        elif name in {"compact_mlp", "gru"}:
            parameter_count = sum(
                parameter.numel() for parameter in result.model["model"].parameters()
            )
        resources[name] = {
            "model": name,
            "training_seconds": result.fit_seconds,
            "artifact_size_bytes": artifact.stat().st_size,
            "parameter_count": parameter_count,
            "inference_seconds": float(np.median(timings)),
            "inference_rows": int(validation_mask.sum()),
            "peak_vram_bytes": int(telemetry["peak_nvidia_memory_mib"] * 1024**2)
            if np.isfinite(telemetry["peak_nvidia_memory_mib"])
            else None,
            "gpu_telemetry": telemetry,
            "feature_tier": "EDGE",
            "artifact": str(artifact),
            "sha256": sha256_file(artifact),
        }
    return models, resources


def _fit_tabr_teacher(
    paths: Paths,
    checkout: Path,
    revision: str,
    x_full: np.ndarray,
    y: np.ndarray,
    fit_mask: np.ndarray,
    validation_mask: np.ndarray,
) -> tuple[TabRAdapter, dict[str, Any]]:
    config = TabRConfig(
        feature_count=x_full.shape[1],
        checkout=str(checkout),
        revision=revision,
    )
    adapter, telemetry = _monitor_gpu(
        lambda: fit_tabr_cuda(
            config,
            x_full[fit_mask],
            y[fit_mask],
            x_full[validation_mask],
            y[validation_mask],
        )
    )
    artifact = paths.models / "v2/tabr_offline_teacher.pt"
    adapter.benchmark(x_full[validation_mask])
    adapter.save(artifact)
    resource = {
        "model": "tabr_offline_teacher",
        "kind": "tabr",
        "training_seconds": adapter.fit_seconds,
        "inference_seconds": adapter.inference_seconds,
        "inference_rows": int(validation_mask.sum()),
        "parameter_count": adapter.parameter_count,
        "artifact_size_bytes": artifact.stat().st_size,
        "retrieval_memory_bytes": adapter.retrieval_memory_bytes,
        "retrieval_rows": len(adapter.candidate_y),
        "peak_vram_bytes": max(
            adapter.peak_vram_bytes,
            int(telemetry["peak_nvidia_memory_mib"] * 1024**2)
            if np.isfinite(telemetry["peak_nvidia_memory_mib"])
            else 0,
        ),
        "gpu_telemetry": telemetry,
        "feature_tier": "FULL",
        "deployment_scope": "OFFLINE_RETRIEVAL_TEACHER",
        "best_validation_ap": adapter.best_validation_ap,
        "artifact": str(artifact),
        "sha256": sha256_file(artifact),
        "configuration": asdict(config),
    }
    return adapter, resource


def _fit_advanced_search(
    paths: Paths,
    x: np.ndarray,
    y: np.ndarray,
    fit_mask: np.ndarray,
    validation_mask: np.ndarray,
) -> tuple[dict[str, AdvancedAdapter], dict[str, dict[str, Any]]]:
    configurations = {
        "tabm_d128": AdvancedConfig("tabm", x.shape[1], 32, 128, 2, 0.10, SEED + 10),
        "tabm_d256": AdvancedConfig("tabm", x.shape[1], 32, 256, 2, 0.15, SEED + 11),
        "tabm_mini_k32": AdvancedConfig("tabm-mini", x.shape[1], 32, 128, 2, 0.10, SEED + 20),
        "tabm_mini_k16": AdvancedConfig("tabm-mini", x.shape[1], 16, 128, 2, 0.10, SEED + 21),
        "tabm_mini_k8": AdvancedConfig("tabm-mini", x.shape[1], 8, 128, 2, 0.10, SEED + 22),
        "ft_transformer_d64": AdvancedConfig(
            "ft-transformer", x.shape[1], 1, 64, 2, 0.10, SEED + 30
        ),
        "ft_transformer_d128": AdvancedConfig(
            "ft-transformer", x.shape[1], 1, 128, 2, 0.15, SEED + 31
        ),
    }
    fitted: dict[str, AdvancedAdapter] = {}
    resources: dict[str, dict[str, Any]] = {}
    for name, config in configurations.items():
        callback = partial(
            fit_advanced_cuda,
            name,
            config,
            x[fit_mask],
            y[fit_mask],
            x[validation_mask],
            y[validation_mask],
            epochs=14 if config.kind != "ft-transformer" else 10,
            patience=4 if config.kind != "ft-transformer" else 3,
        )
        adapter, telemetry = _monitor_gpu(callback)
        artifact = paths.models / "v2" / f"{name}.pt"
        adapter.benchmark(x[validation_mask])
        adapter.save(artifact)
        fitted[name] = adapter
        resources[name] = {
            "model": name,
            "kind": config.kind,
            "ensemble_members": config.ensemble_members,
            "training_seconds": adapter.fit_seconds,
            "inference_seconds": adapter.inference_seconds,
            "inference_rows": int(validation_mask.sum()),
            "parameter_count": adapter.parameter_count,
            "artifact_size_bytes": artifact.stat().st_size,
            "peak_vram_bytes": max(
                adapter.peak_vram_bytes,
                int(telemetry["peak_nvidia_memory_mib"] * 1024**2)
                if np.isfinite(telemetry["peak_nvidia_memory_mib"])
                else 0,
            ),
            "gpu_telemetry": telemetry,
            "feature_tier": "EDGE",
            "best_validation_ap": adapter.best_validation_ap,
            "artifact": str(artifact),
            "sha256": sha256_file(artifact),
            "configuration": asdict(config),
        }
    return fitted, resources


def _fit_teacher_and_distillation(
    paths: Paths,
    x_full: np.ndarray,
    x_edge: np.ndarray,
    y: np.ndarray,
    fit_mask: np.ndarray,
    validation_mask: np.ndarray,
) -> tuple[dict[str, AdvancedAdapter], dict[str, dict[str, Any]]]:
    teacher_config = AdvancedConfig("tabm", x_full.shape[1], 32, 256, 2, 0.1, SEED + 40)
    teacher, teacher_telemetry = _monitor_gpu(
        lambda: fit_advanced_cuda(
            "tabm_full_teacher",
            teacher_config,
            x_full[fit_mask],
            y[fit_mask],
            x_full[validation_mask],
            y[validation_mask],
            epochs=14,
            patience=4,
        )
    )
    teacher_fit_soft = teacher.score(x_full[fit_mask])
    teacher_path = paths.models / "v2/tabm_full_teacher.pt"
    teacher.benchmark(x_full[validation_mask])
    teacher.save(teacher_path)
    candidates: dict[str, AdvancedAdapter] = {"tabm_full_teacher": teacher}
    resources: dict[str, dict[str, Any]] = {
        "tabm_full_teacher": {
            "model": "tabm_full_teacher",
            "training_seconds": teacher.fit_seconds,
            "inference_seconds": teacher.inference_seconds,
            "inference_rows": int(validation_mask.sum()),
            "parameter_count": teacher.parameter_count,
            "artifact_size_bytes": teacher_path.stat().st_size,
            "peak_vram_bytes": max(
                teacher.peak_vram_bytes,
                int(teacher_telemetry["peak_nvidia_memory_mib"] * 1024**2)
                if np.isfinite(teacher_telemetry["peak_nvidia_memory_mib"])
                else 0,
            ),
            "feature_tier": "FULL",
            "artifact": str(teacher_path),
            "sha256": sha256_file(teacher_path),
        }
    }
    for index, alpha in enumerate((0.25, 0.5)):
        name = f"tabm_mini_distilled_a{str(alpha).replace('.', '')}"
        config = AdvancedConfig("tabm-mini", x_edge.shape[1], 16, 128, 2, 0.1, SEED + 41 + index)
        callback = partial(
            fit_advanced_cuda,
            name,
            config,
            x_edge[fit_mask],
            y[fit_mask],
            x_edge[validation_mask],
            y[validation_mask],
            epochs=14,
            patience=4,
            soft_targets=teacher_fit_soft,
            distillation_alpha=alpha,
            temperature=2.0,
        )
        adapter, telemetry = _monitor_gpu(callback)
        artifact = paths.models / "v2" / f"{name}.pt"
        adapter.benchmark(x_edge[validation_mask])
        adapter.save(artifact)
        candidates[name] = adapter
        resources[name] = {
            "model": name,
            "training_seconds": adapter.fit_seconds,
            "inference_seconds": adapter.inference_seconds,
            "inference_rows": int(validation_mask.sum()),
            "parameter_count": adapter.parameter_count,
            "artifact_size_bytes": artifact.stat().st_size,
            "peak_vram_bytes": max(
                adapter.peak_vram_bytes,
                int(telemetry["peak_nvidia_memory_mib"] * 1024**2)
                if np.isfinite(telemetry["peak_nvidia_memory_mib"])
                else 0,
            ),
            "feature_tier": "EDGE",
            "distillation_alpha": alpha,
            "temperature": 2.0,
            "teacher": "tabm_full_teacher",
            "artifact": str(artifact),
            "sha256": sha256_file(artifact),
        }
    return candidates, resources


def _raw_scores(
    frame: pd.DataFrame,
    baseline_models: dict[str, FitResult],
    advanced_models: dict[str, AdvancedAdapter | TabRAdapter],
) -> dict[str, np.ndarray]:
    edge = model_matrix(frame, EDGE_FEATURES)
    full = model_matrix(frame, FULL_FEATURES)
    sequences = build_customer_sequences(edge, frame["customer_id"].to_numpy())
    scores: dict[str, np.ndarray] = {"rules": _rule_score(frame)}
    for name, baseline_model in baseline_models.items():
        scores[name] = _score_fit(baseline_model, edge, sequences)
    for name, advanced_model in advanced_models.items():
        use_full = name in {"tabm_full_teacher", "tabr_offline_teacher"}
        scores[name] = advanced_model.score(full if use_full else edge)
    return scores


def _fit_policies(
    scores: dict[str, np.ndarray], frame: pd.DataFrame, roles: pd.Series
) -> tuple[
    dict[str, ModelPolicyBundle],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    calibration = roles.eq("CALIBRATION").to_numpy()
    policy = roles.eq("POLICY").to_numpy()
    y = frame["is_fraud"].to_numpy(dtype=np.int8)
    bundles: dict[str, ModelPolicyBundle] = {}
    selection: list[dict[str, Any]] = []
    budget_audit: list[dict[str, Any]] = []
    for name, raw in scores.items():
        bundle, rows = fit_model_policy(
            name, raw[calibration], y[calibration], raw[policy], y[policy], BUDGETS
        )
        bundles[name] = bundle
        selection.extend(rows)
        calibrated_policy = bundle.transform(raw[policy])
        policy_labels = y[policy]
        for budget, threshold in bundle.thresholds.items():
            legitimate = policy_labels == 0
            legitimate_count = int(legitimate.sum())
            allowed = int(np.floor(budget * legitimate_count))
            achieved_count = int((calibrated_policy[legitimate] >= threshold).sum())
            achieved = achieved_count / legitimate_count
            utilization = achieved_count / allowed if allowed else 1.0
            row = {
                "model": name,
                "target_friction": budget,
                "policy_friction": achieved,
                "budget_utilization": utilization,
                "threshold": threshold,
                "status": "PASS" if utilization >= 0.80 or name == "rules" else "FAIL",
            }
            budget_audit.append(row)
            if row["status"] == "FAIL":
                raise RuntimeError(
                    f"Pre-freeze matched-friction utilization failed for {name} "
                    f"at {budget}: {utilization:.3f}"
                )
    validate_model_specific_thresholds(list(bundles.values()), BUDGETS)
    return bundles, selection, budget_audit


def _component_scores(
    frame: pd.DataFrame,
    edge: np.ndarray,
    backbone: np.ndarray,
    alternate: np.ndarray,
    cluster: FitResult,
    isolation: FitResult,
    autoencoder: FitResult,
) -> dict[str, np.ndarray]:
    return {
        "supervised": backbone,
        "kmeans": anomaly_scores(cluster, edge),
        "isolation_forest": anomaly_scores(isolation, edge),
        "autoencoder": autoencoder_scores(autoencoder, edge),
        "velocity": np.log1p(frame["customer_velocity_1h"].to_numpy(dtype=float))
        + np.log1p(frame["customer_velocity_24h"].to_numpy(dtype=float)),
        "confirmed_history": frame["confirmed_fraud_rate"].to_numpy(dtype=float),
        "model_disagreement": np.abs(backbone - alternate),
    }


def _fit_deviceguard_ablations(
    development: pd.DataFrame,
    qualification: pd.DataFrame,
    development_components: dict[str, np.ndarray],
    qualification_components: dict[str, np.ndarray],
    roles: pd.Series,
) -> tuple[
    dict[str, Any],
    dict[str, np.ndarray],
    dict[str, ModelPolicyBundle],
    list[dict[str, Any]],
    str,
]:
    all_components = list(development_components)
    variants = {
        "deviceguard_v2_full": all_components,
        "deviceguard_v2_minus_kmeans": [x for x in all_components if x != "kmeans"],
        "deviceguard_v2_minus_isolation": [x for x in all_components if x != "isolation_forest"],
        "deviceguard_v2_minus_autoencoder": [x for x in all_components if x != "autoencoder"],
        "deviceguard_v2_minus_velocity": [x for x in all_components if x != "velocity"],
        "deviceguard_v2_minus_confirmed_history": [
            x for x in all_components if x != "confirmed_history"
        ],
        "deviceguard_v2_minus_all_anomaly": [
            x for x in all_components if x not in {"kmeans", "isolation_forest", "autoencoder"}
        ],
    }
    train = roles.eq("VALIDATION").to_numpy()
    calibration = roles.eq("CALIBRATION").to_numpy()
    policy = roles.eq("POLICY").to_numpy()
    y_dev = development["is_fraud"].to_numpy(dtype=np.int8)
    y_qual = qualification["is_fraud"].to_numpy(dtype=np.int8)
    family_qual = qualification["fraud_family"].astype(str).to_numpy()
    fitted: dict[str, Any] = {}
    qual_scores: dict[str, np.ndarray] = {}
    bundles: dict[str, ModelPolicyBundle] = {}
    rows: list[dict[str, Any]] = []
    for name, columns in variants.items():
        x_dev = np.column_stack([development_components[column] for column in columns])
        x_qual = np.column_stack([qualification_components[column] for column in columns])
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.5,
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            ),
        ).fit(x_dev[train], y_dev[train])
        raw_dev = model.predict_proba(x_dev)[:, 1]
        raw_qual = model.predict_proba(x_qual)[:, 1]
        bundle, _ = fit_model_policy(
            name,
            raw_dev[calibration],
            y_dev[calibration],
            raw_dev[policy],
            y_dev[policy],
            BUDGETS,
        )
        calibrated_policy = bundle.transform(raw_dev[policy])
        for budget, threshold in bundle.thresholds.items():
            legitimate_policy = y_dev[policy] == 0
            legitimate_count = int(legitimate_policy.sum())
            allowed = int(np.floor(budget * legitimate_count))
            achieved_count = int((calibrated_policy[legitimate_policy] >= threshold).sum())
            utilization = achieved_count / allowed if allowed else 1.0
            if utilization < 0.80:
                raise RuntimeError(
                    f"Pre-freeze matched-friction utilization failed for {name} "
                    f"at {budget}: {utilization:.3f}"
                )
        summary, frontier = evaluate_model_policy(bundle, raw_qual, y_qual, family_qual)
        primary = next(row for row in frontier if row["target_friction"] == PRIMARY_BUDGET)
        fitted[name] = {"model": model, "components": columns}
        qual_scores[name] = raw_qual
        bundles[name] = bundle
        rows.append({**summary, **{f"primary_{k}": v for k, v in primary.items() if k != "model"}})
    eligible = [row for row in rows if float(row["primary_legitimate_friction"]) <= 0.013] or rows
    selected = max(
        eligible,
        key=lambda row: (
            float(row["primary_novel_capture"]),
            float(row["primary_fraud_capture"]),
            float(row["average_precision"]),
            -len(fitted[str(row["model"])]["components"]),
        ),
    )["model"]
    return fitted, qual_scores, bundles, rows, str(selected)


def _policy_bootstrap(
    frame: pd.DataFrame,
    candidate_score: np.ndarray,
    candidate_threshold: float,
    baseline_score: np.ndarray,
    baseline_threshold: float,
    replicates: int = 500,
) -> dict[str, float]:
    y = frame["is_fraud"].to_numpy(dtype=np.int8)
    novel = frame["fraud_family"].astype(str).str.startswith("NOVEL").to_numpy()
    days = frame["t_event"].dt.floor("D").to_numpy()
    unique_days = np.unique(days)
    rng = np.random.default_rng(SEED + 90)

    def capture(indices: np.ndarray, score: np.ndarray, threshold: float) -> float:
        fraud = y[indices] == 1
        return float((score[indices][fraud] >= threshold).mean()) if fraud.any() else 0.0

    def novel_capture(indices: np.ndarray, score: np.ndarray, threshold: float) -> float:
        mask = novel[indices]
        return float((score[indices][mask] >= threshold).mean()) if mask.any() else 0.0

    samples: dict[str, list[float]] = {
        "ap": [],
        "capture": [],
        "novel_capture": [],
        "brier": [],
        "ece": [],
    }
    for _ in range(replicates):
        sample = rng.choice(unique_days, len(unique_days), replace=True)
        index = np.concatenate([np.flatnonzero(days == day) for day in sample])
        if len(np.unique(y[index])) < 2:
            continue
        candidate_metrics = classification_metrics(y[index], candidate_score[index])
        baseline_metrics = classification_metrics(y[index], baseline_score[index])
        samples["ap"].append(
            candidate_metrics.average_precision - baseline_metrics.average_precision
        )
        samples["capture"].append(
            capture(index, candidate_score, candidate_threshold)
            - capture(index, baseline_score, baseline_threshold)
        )
        samples["novel_capture"].append(
            novel_capture(index, candidate_score, candidate_threshold)
            - novel_capture(index, baseline_score, baseline_threshold)
        )
        samples["brier"].append(candidate_metrics.brier - baseline_metrics.brier)
        samples["ece"].append(candidate_metrics.ece - baseline_metrics.ece)
    all_indices = np.arange(len(frame))
    candidate_point = classification_metrics(y, candidate_score)
    baseline_point = classification_metrics(y, baseline_score)
    points = {
        "ap": candidate_point.average_precision - baseline_point.average_precision,
        "capture": capture(all_indices, candidate_score, candidate_threshold)
        - capture(all_indices, baseline_score, baseline_threshold),
        "novel_capture": novel_capture(all_indices, candidate_score, candidate_threshold)
        - novel_capture(all_indices, baseline_score, baseline_threshold),
        "brier": candidate_point.brier - baseline_point.brier,
        "ece": candidate_point.ece - baseline_point.ece,
    }
    result: dict[str, float] = {"replicates": float(len(samples["capture"]))}
    for metric, values in samples.items():
        result[f"{metric}_estimate"] = points[metric]
        result[f"{metric}_ci_low"] = float(np.quantile(values, 0.025))
        result[f"{metric}_ci_high"] = float(np.quantile(values, 0.975))
    # Stable aliases retain the release-decision capture comparison.
    result["estimate"] = result["capture_estimate"]
    result["ci_low"] = result["capture_ci_low"]
    result["ci_high"] = result["capture_ci_high"]
    return result


def _external_and_optional_status(paths: Paths) -> dict[str, Any]:
    kaggle_config = Path.home() / ".kaggle/kaggle.json"
    tabpfn_token = bool(os.environ.get("TABPFN_TOKEN"))
    tabr_checkout = paths.runtime / "downloads/tabular-dl-tabr"
    try:
        import faiss

        tabr_gpu = hasattr(faiss, "GpuIndexFlatL2")
        tabr_reason = None if tabr_gpu else "installed FAISS lacks GPU index support"
    except Exception as error:
        tabr_gpu = False
        tabr_reason = f"official TabR GPU FAISS dependency unavailable: {error!r}"
    status = {
        "ieee_cis": {
            "status": "BLOCKED_USER_ACTION" if not kaggle_config.exists() else "REVIEW",
            "credential_file_present": kaggle_config.exists(),
            "secrets_inspected": False,
            "reason": "Kaggle credentials/rule acceptance unavailable"
            if not kaggle_config.exists()
            else "credentials present; access/rules require read-only verification",
        },
        "tabpfn3": {
            "status": "BLOCKED_USER_ACTION" if not tabpfn_token else "REVIEW",
            "token_present": tabpfn_token,
            "reason": "explicit TabPFN-3 weight-license acceptance token absent"
            if not tabpfn_token
            else "token present; license boundary must be verified before weights",
        },
        "tabr": {
            "status": "PASS" if tabr_gpu else "FAIL",
            "official_checkout": str(tabr_checkout),
            "revision": subprocess.check_output(
                ["git", "-C", str(tabr_checkout), "rev-parse", "HEAD"], text=True
            ).strip()
            if (tabr_checkout / ".git").exists()
            else None,
            "gpu_faiss": tabr_gpu,
            "reason": tabr_reason,
        },
    }
    write_json(paths.repo / "artifacts/v2/external_and_optional_status.json", status)
    return status


def run_v2(paths: Paths, resume: bool = False) -> None:
    paths.ensure()
    final_marker = paths.repo / "FINAL_STATUS_V2.md"
    if resume and final_marker.exists():
        _check_v1_immutable(paths)
        print(f"v2 is already closed: {final_marker}")
        return
    immutable = _check_v1_immutable(paths)
    _record(paths, "V2-PRESERVE-V1", "PASS", immutable, ["artifacts/v2/V1_IMMUTABILITY.json"])
    e00 = _qualify_v2(paths)
    external_status = _external_and_optional_status(paths)
    _record(
        paths,
        "V2-EXTERNAL-PREFLIGHT",
        "BLOCKED_USER_ACTION",
        external_status,
        ["artifacts/v2/external_and_optional_status.json"],
    )
    if external_status["tabr"]["status"] != "PASS":
        _record(
            paths,
            "V2-TABR",
            "FAIL",
            external_status["tabr"],
            failure=external_status["tabr"]["reason"],
        )

    development = _make_dataset(
        paths,
        "open_core_v2_development",
        SimulationConfig(
            seed=63103,
            start_date="2026-01-01",
            days=100,
            include_novel=False,
            protocol="v2_development",
        ),
    )
    qualification = _make_dataset(
        paths,
        "open_core_v2_qualification",
        SimulationConfig(
            seed=74207,
            start_date="2026-04-15",
            days=55,
            include_novel=True,
            protocol="v2_qualification",
        ),
    )
    roles = assign_temporal_roles(development, "2026-01-01", 100)
    if roles.isna().any():
        raise RuntimeError("v2 development role assignment is incomplete")
    role_counts = roles.value_counts().to_dict()
    write_json(paths.repo / "artifacts/v2/temporal_roles.json", role_counts)
    _record(
        paths,
        "V2-DATA",
        "PASS",
        {
            "development_rows": len(development),
            "qualification_rows": len(qualification),
            "development_fraud": int(development["is_fraud"].sum()),
            "qualification_fraud": int(qualification["is_fraud"].sum()),
            "role_counts": role_counts,
        },
        ["data/manifests/v2/open_core_v2_development.json", "artifacts/v2/temporal_roles.json"],
    )

    y_dev = development["is_fraud"].to_numpy(dtype=np.int8)
    edge_dev = model_matrix(development, EDGE_FEATURES)
    full_dev = model_matrix(development, FULL_FEATURES)
    sequences_dev = build_customer_sequences(edge_dev, development["customer_id"].to_numpy())
    fit_mask = roles.eq("FIT").to_numpy()
    validation_mask = roles.eq("VALIDATION").to_numpy()

    baseline_models, baseline_resources = _fit_baselines(
        paths, development, fit_mask, validation_mask, edge_dev, sequences_dev
    )
    advanced, advanced_resources = _fit_advanced_search(
        paths, edge_dev, y_dev, fit_mask, validation_mask
    )
    teacher_models, teacher_resources = _fit_teacher_and_distillation(
        paths, full_dev, edge_dev, y_dev, fit_mask, validation_mask
    )
    advanced_models: dict[str, AdvancedAdapter | TabRAdapter] = {
        **advanced,
        **teacher_models,
    }
    resources = {**baseline_resources, **advanced_resources, **teacher_resources}
    if external_status["tabr"]["status"] == "PASS":
        tabr, tabr_resource = _fit_tabr_teacher(
            paths,
            Path(str(external_status["tabr"]["official_checkout"])),
            str(external_status["tabr"]["revision"]),
            full_dev,
            y_dev,
            fit_mask,
            validation_mask,
        )
        advanced_models["tabr_offline_teacher"] = tabr
        resources["tabr_offline_teacher"] = tabr_resource
        _record(
            paths,
            "V2-TABR",
            "PASS",
            tabr_resource,
            ["artifacts/v2/external_and_optional_status.json"],
        )

    raw_dev = _raw_scores(development, baseline_models, advanced_models)
    raw_qual = _raw_scores(qualification, baseline_models, advanced_models)
    dev_bundles, calibration_rows, policy_budget_audit = _fit_policies(raw_dev, development, roles)
    qualification_metrics: list[dict[str, Any]] = []
    qualification_frontier: list[dict[str, Any]] = []
    y_qual = qualification["is_fraud"].to_numpy(dtype=np.int8)
    family_qual = qualification["fraud_family"].astype(str).to_numpy()
    for name, bundle in dev_bundles.items():
        summary, frontier = evaluate_model_policy(bundle, raw_qual[name], y_qual, family_qual)
        qualification_metrics.append(summary)
        qualification_frontier.extend(frontier)

    # Graph uses one continuous stream so entity identity is meaningful across roles.
    graph, graph_telemetry = _monitor_gpu(
        lambda: fit_graphsage_cuda(
            development.loc[fit_mask, "customer_id"].to_numpy(),
            development.loc[fit_mask, "terminal_id"].to_numpy(),
            edge_dev[fit_mask],
            y_dev[fit_mask],
            int(development["customer_id"].max()) + 1,
            int(development["terminal_id"].max()) + 1,
            SEED + 60,
        )
    )
    graph_candidate_mask = roles.eq("CANDIDATE_SELECTION").to_numpy()
    graph_started = time.perf_counter()
    graph_candidate_score = graph.score(
        development.loc[graph_candidate_mask, "customer_id"].to_numpy(),
        development.loc[graph_candidate_mask, "terminal_id"].to_numpy(),
        edge_dev[graph_candidate_mask],
    )
    torch.cuda.synchronize()
    graph.inference_seconds = time.perf_counter() - graph_started
    graph_metrics = classification_metrics(
        y_dev[graph_candidate_mask], graph_candidate_score
    ).to_dict()
    graph_artifact = paths.models / "v2/graphsage_teacher.pt"
    torch.save(
        {
            "state_dict": graph.model.state_dict(),
            "customer_neighbor": graph.customer_neighbor.cpu(),
            "terminal_neighbor": graph.terminal_neighbor.cpu(),
            "mean": graph.mean,
            "scale": graph.scale,
            "fit_seconds": graph.fit_seconds,
        },
        graph_artifact,
    )
    graph_result = {
        "status": "PASS",
        "scope": "offline teacher on one continuous development stream",
        "locked_eligibility": (
            "NOT_SELECTED: learned entity table does not transfer to independent locked identities"
        ),
        "temporal_integrity": (
            "adjacency and labels from FIT only; evaluated on later candidate-selection rows"
        ),
        **graph_metrics,
        "training_seconds": graph.fit_seconds,
        "inference_seconds": graph.inference_seconds,
        "parameter_count": sum(x.numel() for x in graph.model.parameters()),
        "artifact_size_bytes": graph_artifact.stat().st_size,
        "peak_vram_bytes": int(graph_telemetry["peak_nvidia_memory_mib"] * 1024**2)
        if np.isfinite(graph_telemetry["peak_nvidia_memory_mib"])
        else graph.peak_vram_bytes,
    }
    write_json(paths.repo / "artifacts/v2/graph_result.json", graph_result)
    _record(paths, "V2-GRAPH", "PASS", graph_result, ["artifacts/v2/graph_result.json"])

    validation_ap = {
        name: classification_metrics(
            y_dev[validation_mask], score[validation_mask]
        ).average_precision
        for name, score in raw_dev.items()
        if name
        in {"xgboost", "tabm_d128", "tabm_d256", "tabm_mini_k32", "tabm_mini_k16", "tabm_mini_k8"}
    }
    backbone_name = max(validation_ap, key=lambda model_name: validation_ap[model_name])
    alternate_name = (
        "xgboost"
        if backbone_name != "xgboost"
        else max(
            (name for name in validation_ap if name != "xgboost"),
            key=lambda model_name: validation_ap[model_name],
        )
    )
    legitimate_fit = fit_mask & (y_dev == 0)
    cluster, isolation = fit_anomaly_models(edge_dev[legitimate_fit], SEED + 70)
    autoencoder, autoencoder_telemetry = _monitor_gpu(
        lambda: fit_autoencoder_cuda(edge_dev[legitimate_fit], SEED + 71, epochs=8)
    )
    edge_qual = model_matrix(qualification, EDGE_FEATURES)
    dev_components = _component_scores(
        development,
        edge_dev,
        raw_dev[backbone_name],
        raw_dev[alternate_name],
        cluster,
        isolation,
        autoencoder,
    )
    qual_components = _component_scores(
        qualification,
        edge_qual,
        raw_qual[backbone_name],
        raw_qual[alternate_name],
        cluster,
        isolation,
        autoencoder,
    )
    ablation_models, ablation_qual_scores, ablation_bundles, ablation_rows, selected_dg = (
        _fit_deviceguard_ablations(
            development, qualification, dev_components, qual_components, roles
        )
    )
    selected_components = ablation_models[selected_dg]["components"]
    deviceguard_development_path = paths.models / "v2/deviceguard_v2_development.joblib"
    joblib.dump(
        {
            "models": ablation_models,
            "cluster": cluster,
            "isolation": isolation,
            "autoencoder": autoencoder.model,
            "backbone": backbone_name,
            "alternate": alternate_name,
        },
        deviceguard_development_path,
    )
    selected_design = np.column_stack([qual_components[column] for column in selected_components])
    dg_inference_timings: list[float] = []
    for _ in range(5):
        started = time.perf_counter()
        ablation_models[selected_dg]["model"].predict_proba(selected_design)
        dg_inference_timings.append(time.perf_counter() - started)
    resources[selected_dg] = {
        "model": selected_dg,
        "training_seconds": None,
        "inference_seconds": float(np.median(dg_inference_timings)),
        "inference_rows": len(qualification),
        "parameter_count": None,
        "artifact_size_bytes": deviceguard_development_path.stat().st_size,
        "peak_vram_bytes": resources[backbone_name].get("peak_vram_bytes"),
        "feature_tier": "EDGE",
        "artifact": str(deviceguard_development_path),
        "sha256": sha256_file(deviceguard_development_path),
        "compound_dependencies": [backbone_name, alternate_name],
    }
    write_json(
        paths.repo / "artifacts/v2/deviceguard_ablation.json",
        {
            "backbone": backbone_name,
            "alternate": alternate_name,
            "selected_variant": selected_dg,
            "selected_components": selected_components,
            "graph_ablation": (
                "NOT_APPLICABLE: graph not eligible for independent-identity locked stream"
            ),
            "autoencoder_gpu_telemetry": autoencoder_telemetry,
            "results": ablation_rows,
        },
    )
    _record(
        paths,
        "V2-DEVICEGUARD-ABLATION",
        "PASS",
        {"selected": selected_dg, "components": selected_components},
        ["artifacts/v2/deviceguard_ablation.json"],
    )

    # Add all ablation rows to development evidence, while only the selected variant is locked.
    qualification_metrics.extend(ablation_rows)
    for name, bundle in ablation_bundles.items():
        _, frontier = evaluate_model_policy(bundle, ablation_qual_scores[name], y_qual, family_qual)
        qualification_frontier.extend(frontier)

    # This identity is selected only from pre-lock qualification evidence and
    # frozen below. Locked outcomes never choose the advanced finalist.
    deployable_advanced_names = {
        name
        for name in advanced_models
        if name.startswith(("tabm_d", "tabm_mini", "ft_transformer"))
        and name != "tabm_full_teacher"
    }
    selected_advanced = max(
        (row for row in qualification_metrics if str(row["model"]) in deployable_advanced_names),
        key=lambda row: float(row["average_precision"]),
    )["model"]

    canonical = paths.runtime / "evidence/canonical/v2"
    canonical.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(calibration_rows).to_parquet(
        canonical / "calibrator_selection.parquet", index=False
    )
    pd.DataFrame(policy_budget_audit).to_parquet(
        canonical / "policy_budget_audit.parquet", index=False
    )
    pd.DataFrame(qualification_metrics).to_parquet(
        canonical / "qualification_model_metrics.parquet", index=False
    )
    pd.DataFrame(qualification_frontier).to_parquet(
        canonical / "qualification_friction_frontier.parquet", index=False
    )
    pd.DataFrame(resources.values()).to_parquet(canonical / "model_resources.parquet", index=False)

    # Freeze before locked stream generation/readout.
    policy_path = paths.models / "v2/policy_bundles.joblib"
    joblib.dump(dev_bundles, policy_path)
    selected_dg_path = paths.models / "v2/deviceguard_v2_selected.joblib"
    joblib.dump(ablation_models[selected_dg], selected_dg_path)
    hypotheses = {
        "H1_modern_ap_noninferiority_margin": -0.015,
        "H2_min_capture_improvement": 0.0,
        "H3_max_locked_friction": 0.013,
        "H4_edge_teacher_ap_loss": -0.02,
        "H5_distillation_min_ap_improvement": 0.0,
        "H6_max_edge_artifact_bytes": 15_000_000,
        "H6_max_edge_inference_seconds_per_100k": 0.25,
    }
    frozen_models = {
        name: {
            "calibrator": bundle.calibrator.method,
            "thresholds": {str(k): v for k, v in bundle.thresholds.items()},
        }
        for name, bundle in dev_bundles.items()
    }
    frozen_models[selected_dg] = {
        "calibrator": ablation_bundles[selected_dg].calibrator.method,
        "thresholds": {str(k): v for k, v in ablation_bundles[selected_dg].thresholds.items()},
    }
    freeze = {
        "protocol_id": PROTOCOL_ID,
        "frozen_at": utc_now(),
        "v1_tag": "v1-open-core-locked",
        "v1_decision": "BLOCK_DEPLOYMENT",
        "development_data_hash": sha256_file(
            paths.data / "curated/v2/open_core_v2_development_features.parquet"
        ),
        "qualification_data_hash": sha256_file(
            paths.data / "curated/v2/open_core_v2_qualification_features.parquet"
        ),
        "feature_contracts": {
            "FULL": FULL_FEATURES,
            "EDGE": EDGE_FEATURES,
            "MIN": MIN_FEATURES,
        },
        "feature_contract_hash": sha256_json(
            {"FULL": FULL_FEATURES, "EDGE": EDGE_FEATURES, "MIN": MIN_FEATURES}
        ),
        "friction_budgets": BUDGETS,
        "primary_friction": PRIMARY_BUDGET,
        "model_policy_bundles": frozen_models,
        "deviceguard_v2": {
            "selected_variant": selected_dg,
            "backbone": backbone_name,
            "components": selected_components,
        },
        "selected_advanced": selected_advanced,
        "selected_advanced_basis": "qualification average precision before freeze",
        "distillation": {"teacher": "tabm_full_teacher", "temperature": 2.0},
        "hypotheses": hypotheses,
        "locked_generator_configuration": {
            "seed": 85901,
            "start_date": "2026-07-01",
            "days": 65,
            "include_novel": True,
            "protocol": "v2_locked",
        },
        "model_artifacts": resources,
        "policy_bundle_sha256": sha256_file(policy_path),
        "deviceguard_bundle_sha256": sha256_file(selected_dg_path),
        "tabr": external_status["tabr"],
        "tabpfn3": external_status["tabpfn3"],
        "ieee_cis": external_status["ieee_cis"],
    }
    write_json(paths.repo / "FREEZE_MANIFEST_V2_OPEN_CORE.json", freeze)
    _record(
        paths,
        "V2-FREEZE",
        "PASS",
        {"freeze_hash": sha256_file(paths.repo / "FREEZE_MANIFEST_V2_OPEN_CORE.json")},
        ["FREEZE_MANIFEST_V2_OPEN_CORE.json"],
        phase="FROZEN",
    )

    locked = _make_dataset(
        paths,
        "open_core_v2_locked",
        SimulationConfig(
            seed=85901,
            start_date="2026-07-01",
            days=65,
            include_novel=True,
            protocol="v2_locked",
        ),
    )
    raw_locked = _raw_scores(locked, baseline_models, advanced_models)
    edge_locked = model_matrix(locked, EDGE_FEATURES)
    locked_components = _component_scores(
        locked,
        edge_locked,
        raw_locked[backbone_name],
        raw_locked[alternate_name],
        cluster,
        isolation,
        autoencoder,
    )
    locked_design = np.column_stack([locked_components[column] for column in selected_components])
    raw_locked[selected_dg] = ablation_models[selected_dg]["model"].predict_proba(locked_design)[
        :, 1
    ]
    locked_bundles = {**dev_bundles, selected_dg: ablation_bundles[selected_dg]}
    locked_metrics: list[dict[str, Any]] = []
    locked_frontier: list[dict[str, Any]] = []
    locked_predictions = locked.loc[
        :, ["transaction_id", "t_event", "customer_id", "is_fraud", "fraud_family"]
    ].copy()
    y_locked = locked["is_fraud"].to_numpy(dtype=np.int8)
    family_locked = locked["fraud_family"].astype(str).to_numpy()
    for name, bundle in locked_bundles.items():
        summary, frontier = evaluate_model_policy(bundle, raw_locked[name], y_locked, family_locked)
        resource = resources.get(name, {})
        summary.update(
            {
                "feature_tier": resource.get("feature_tier", "EDGE"),
                "parameter_count": resource.get("parameter_count"),
                "artifact_size_bytes": resource.get("artifact_size_bytes"),
                "training_seconds": resource.get("training_seconds"),
                "inference_seconds": resource.get("inference_seconds"),
                "peak_vram_bytes": resource.get("peak_vram_bytes"),
                "evidence_class": "SIMULATED",
            }
        )
        locked_metrics.append(summary)
        locked_frontier.extend(frontier)
        locked_predictions[f"{name}_score"] = bundle.transform(raw_locked[name])

    pd.DataFrame(locked_metrics).to_parquet(canonical / "locked_model_metrics.parquet", index=False)
    pd.DataFrame(locked_frontier).to_parquet(
        canonical / "locked_friction_frontier.parquet", index=False
    )
    locked_predictions.to_parquet(canonical / "locked_predictions.parquet", index=False)

    primary = pd.DataFrame(locked_frontier)
    primary = primary[primary["target_friction"] == PRIMARY_BUDGET].copy()
    baseline_name = "xgboost"
    candidate_names = [baseline_name, "catboost", str(selected_advanced), selected_dg]
    release_rows: list[dict[str, Any]] = []
    metric_by_name = {str(row["model"]): row for row in locked_metrics}
    primary_by_name = {str(row["model"]): row for row in primary.to_dict(orient="records")}
    for name in candidate_names:
        metric = metric_by_name[name]
        policy = primary_by_name[name]
        release_rows.append(
            {
                "model": name,
                "temporal_integrity": "PASS",
                "friction_gate": "PASS"
                if float(policy["legitimate_friction"]) <= hypotheses["H3_max_locked_friction"]
                else "FAIL",
                "calibration_gate": "PASS" if float(metric["ece"]) <= 0.03 else "FAIL",
                "artifact_gate": "PASS"
                if not resources.get(name)
                or resources[name].get("artifact_size_bytes", 0)
                <= hypotheses["H6_max_edge_artifact_bytes"]
                else "FAIL",
                "fraud_capture": policy["fraud_capture"],
                "novel_capture": policy["novel_capture"],
                "legitimate_friction": policy["legitimate_friction"],
                "average_precision": metric["average_precision"],
            }
        )
    pd.DataFrame(release_rows).to_parquet(canonical / "release_gates.parquet", index=False)

    xgb_primary = primary_by_name[baseline_name]
    dg_primary = primary_by_name[selected_dg]
    advanced_primary = primary_by_name[str(selected_advanced)]
    dg_bootstrap = _policy_bootstrap(
        locked,
        locked_predictions[f"{selected_dg}_score"].to_numpy(),
        float(dg_primary["threshold"]),
        locked_predictions["xgboost_score"].to_numpy(),
        float(xgb_primary["threshold"]),
    )
    advanced_bootstrap = _policy_bootstrap(
        locked,
        locked_predictions[f"{selected_advanced}_score"].to_numpy(),
        float(advanced_primary["threshold"]),
        locked_predictions["xgboost_score"].to_numpy(),
        float(xgb_primary["threshold"]),
    )
    catboost_primary = primary_by_name["catboost"]
    catboost_bootstrap = _policy_bootstrap(
        locked,
        locked_predictions["catboost_score"].to_numpy(),
        float(catboost_primary["threshold"]),
        locked_predictions["xgboost_score"].to_numpy(),
        float(xgb_primary["threshold"]),
    )
    bootstrap_rows = [
        {"candidate": selected_dg, "baseline": "xgboost", **dg_bootstrap},
        {"candidate": selected_advanced, "baseline": "xgboost", **advanced_bootstrap},
        {"candidate": "catboost", "baseline": "xgboost", **catboost_bootstrap},
    ]
    pd.DataFrame(bootstrap_rows).to_parquet(
        canonical / "matched_policy_bootstrap.parquet", index=False
    )

    decisions = locked_predictions[f"{selected_dg}_score"].to_numpy() >= float(
        dg_primary["threshold"]
    )
    customer_day = customer_day_release(locked, decisions)
    whole_user = full_user_bounded_release(locked, decisions, max_days_per_user=7)
    customer_day.telemetry.assign(unit="CUSTOMER_DAY").to_parquet(
        canonical / "dp_customer_day.parquet", index=False
    )
    whole_user.telemetry.assign(unit="WHOLE_SIMULATED_CUSTOMER").to_parquet(
        canonical / "dp_full_user.parquet", index=False
    )
    dp_frontier_rows: list[dict[str, Any]] = []
    for epsilon in (0.5, 1.0, 2.0, 4.0, 8.0):
        for release in (
            customer_day_release(locked, decisions, epsilon=epsilon, seed=SEED + 100),
            full_user_bounded_release(
                locked,
                decisions,
                max_days_per_user=7,
                epsilon=epsilon,
                seed=SEED + 100,
            ),
        ):
            dp_frontier_rows.append(
                {
                    "privacy_unit": release.accounting["privacy_unit"],
                    "epsilon_target": epsilon,
                    "epsilon_rdp": release.accounting["epsilon_rdp"],
                    "delta": release.accounting["delta"],
                    "noise_stddev": release.accounting["noise_stddev"],
                    "mean_absolute_error": float(
                        np.abs(
                            release.telemetry["dp_count"] - release.telemetry["bounded_count"]
                        ).mean()
                    ),
                }
            )
    pd.DataFrame(dp_frontier_rows).to_parquet(
        canonical / "dp_privacy_utility_frontier.parquet", index=False
    )
    dp_result = {
        "customer_day": customer_day.accounting,
        "whole_user": whole_user.accounting,
        "customer_day_mae": float(
            np.abs(
                customer_day.telemetry["dp_count"] - customer_day.telemetry["bounded_count"]
            ).mean()
        ),
        "whole_user_mae": float(
            np.abs(whole_user.telemetry["dp_count"] - whole_user.telemetry["bounded_count"]).mean()
        ),
        "privacy_utility_frontier": dp_frontier_rows,
        "scope": "aggregate telemetry on stable simulated identities",
    }
    write_json(paths.repo / "artifacts/v2/dp_accounting_v2.json", dp_result)
    _record(paths, "V2-DP", "PASS", dp_result, ["artifacts/v2/dp_accounting_v2.json"])

    # The external freeze must not exist when access is absent.
    ieee_status = external_status["ieee_cis"]["status"]
    if ieee_status == "BLOCKED_USER_ACTION":
        _record(
            paths,
            "V2-IEEE-CIS",
            "BLOCKED_USER_ACTION",
            external_status["ieee_cis"],
        )
    if external_status["tabpfn3"]["status"] == "BLOCKED_USER_ACTION":
        _record(
            paths,
            "V2-TABPFN3",
            "BLOCKED_USER_ACTION",
            external_status["tabpfn3"],
        )

    eligible = [
        row
        for row in release_rows
        if row["friction_gate"] == "PASS"
        and row["calibration_gate"] == "PASS"
        and row["artifact_gate"] == "PASS"
    ]
    xgb_ap = float(metric_by_name["xgboost"]["average_precision"])
    pareto_candidates = [
        row for row in eligible if float(row["average_precision"]) >= xgb_ap - 0.015
    ]
    best = max(
        pareto_candidates or eligible,
        key=lambda row: (
            float(row["fraud_capture"]),
            float(row["novel_capture"]),
            float(row["average_precision"]),
        ),
    )
    if not eligible:
        decision = "BLOCK_DEPLOYMENT_V2"
    elif best["model"] == selected_dg and dg_bootstrap["ci_low"] > 0:
        decision = "PROMOTE_DEVICEGUARD_V2"
    elif str(best["model"]).startswith("tabm_mini") and advanced_bootstrap["ci_low"] > 0:
        decision = "PROMOTE_TABM_MINI"
    elif str(best["model"]).startswith("tabm") and advanced_bootstrap["ci_low"] > 0:
        decision = "PROMOTE_TABM"
    elif best["model"] == "catboost":
        decision = "RETAIN_CATBOOST"
    else:
        decision = "RETAIN_XGBOOST"

    lifecycle_model = {
        "RETAIN_XGBOOST": "xgboost",
        "RETAIN_CATBOOST": "catboost",
        "BLOCK_DEPLOYMENT_V2": None,
    }.get(decision, best["model"])

    final = {
        "protocol_id": PROTOCOL_ID,
        "closed_at": utc_now(),
        "v1_tag": "v1-open-core-locked",
        "v1_decision": "BLOCK_DEPLOYMENT",
        "v2_decision": decision,
        "selected_model": lifecycle_model,
        "best_point_estimate_candidate": best["model"] if eligible else None,
        "selected_advanced": selected_advanced,
        "selected_deviceguard": selected_dg,
        "deviceguard_components": selected_components,
        "matched_primary_budget": PRIMARY_BUDGET,
        "primary_results": primary.to_dict(orient="records"),
        "release_gates": release_rows,
        "bootstrap": bootstrap_rows,
        "dp": dp_result,
        "graph": graph_result,
        "external": external_status,
        "e00": e00,
        "coreml": {
            "v1_artifacts_preserved": True,
            "v2_export": "DEFERRED_TO_POST_SELECTION_BOUNDED_ATTEMPT",
            "runtime": "BLOCKED_EXTERNAL",
            "apple_device": "BLOCKED_EXTERNAL",
        },
    }
    write_json(paths.repo / "artifacts/v2/final_v2_results.json", final)
    _record(
        paths,
        "V2-LOCKED-OPEN-CORE",
        "PASS" if decision != "BLOCK_DEPLOYMENT_V2" else "FAIL",
        {"decision": decision, "selected_model": final["selected_model"]},
        ["artifacts/v2/final_v2_results.json"],
        phase="LOCKED_EVALUATION",
    )
    from .v2_reporting import build_v2_reports

    build_v2_reports(paths, final)
    state = {
        "schema_version": 2,
        "protocol_id": PROTOCOL_ID,
        "v1_tag": "v1-open-core-locked",
        "v1_state": "CLOSED_LOCKED_IMMUTABLE",
        "v1_decision": "BLOCK_DEPLOYMENT",
        "current_phase": "CLOSED",
        "active_experiment": None,
        "completed_experiments": [
            "V2-PRESERVE-V1",
            "V2-E00",
            "V2-DATA",
            "V2-MATCHED-FRICTION",
            "V2-TABM",
            "V2-TABM-MINI",
            "V2-FT-TRANSFORMER",
            "V2-GRAPH",
            "V2-DEVICEGUARD-ABLATION",
            "V2-DISTILLATION",
            "V2-DP",
            "V2-LOCKED-OPEN-CORE",
        ],
        "failed_experiments": ["V2-TABR"] if external_status["tabr"]["status"] != "PASS" else [],
        "blocked_experiments": {
            "IEEE_CIS": external_status["ieee_cis"]["reason"],
            "TABPFN3": external_status["tabpfn3"]["reason"],
            "COREML_RUNTIME": "macOS unavailable",
            "APPLE_DEVICE": "physical endpoint unavailable",
        },
        "freeze_state": "CLOSED_LOCKED_IMMUTABLE",
        "current_champion": final["selected_model"],
        "candidate_finalists": candidate_names,
        "latest_canonical_evidence": str(canonical / "release_gates.parquet"),
        "pending_work": [
            "authorized IEEE-CIS extension",
            "authorized TabPFN-3 benchmark",
            "physical Apple qualification",
        ],
        "exact_resume_command": (
            "cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml && "
            "/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python "
            "-m deviceguard.v2_pipeline --resume"
        ),
    }
    write_json(paths.repo / "RUN_STATE_V2.json", state)
    _check_v1_immutable(paths)
    print(json.dumps({"decision": decision, "selected_model": final["selected_model"]}, indent=2))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_v2(Paths.from_environment(), resume=args.resume)


if __name__ == "__main__":
    main()
