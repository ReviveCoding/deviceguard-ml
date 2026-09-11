"""Controlled EDGE ladder, same-seed distillation, freezes, and v5 readout."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import torch
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import Paths
from .governance import sha256_file, sha256_json, utc_now, write_json
from .metrics import classification_metrics, policy_metrics, recall_at_fpr
from .v2_models import AdvancedAdapter, AdvancedConfig, _forward, _make_model
from .v2_policy import ModelPolicyBundle, fit_model_policy
from .v4_models import GpuMemoryMonitor
from .v5_protocol import FRICTION_BUDGETS, MODELS, PROTOCOL_ID

SEED = 20260907
DISTILL_SEED = 20260957
NON_TABPFN_SPECS: dict[str, dict[str, str]] = {
    "logistic_edge": {"kind": "logistic", "suffix": "joblib"},
    "xgboost_edge": {"kind": "xgboost", "suffix": "ubj"},
    "catboost_edge": {"kind": "catboost", "suffix": "cbm"},
    "tabm_edge": {"kind": "tabm", "suffix": "pt"},
    "tabm_mini_edge": {"kind": "tabm-mini", "suffix": "pt"},
    "ft_transformer_edge": {"kind": "ft-transformer", "suffix": "pt"},
}
DISTILL_MODELS = ("tabm_mini_edge_plain", "tabm_mini_edge_distilled")


def _load_freeze_a(paths: Paths) -> dict[str, Any]:
    path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json"
    freeze = json.loads(path.read_text())
    if freeze["locked_readout"] != "PROHIBITED_UNTIL_FREEZE_B":
        raise RuntimeError("Freeze A locked readout gate is absent")
    return cast(dict[str, Any], freeze)


def _load_data(
    paths: Paths,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    encoder_path = paths.data / "curated/v5/encoder.json"
    encoder = json.loads(encoder_path.read_text())
    edge = np.load(paths.data / "curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    # Keep outcome/time arrays lazy so development-only phases touch only the
    # role indices they are explicitly authorized to use.
    labels = np.load(paths.data / "curated/v5/labels.npy", mmap_mode="r")
    transaction_dt = np.load(paths.data / "curated/v5/transaction_dt.npy", mmap_mode="r")
    role_file = np.load(paths.data / "validated/v5/role_indices.npz")
    roles = {name: role_file[name] for name in role_file.files}
    return edge, labels, transaction_dt, roles, encoder


def _edge(full: np.ndarray, indices: np.ndarray, encoder: dict[str, Any]) -> np.ndarray:
    del encoder
    return np.ascontiguousarray(full[indices], dtype=np.float32)


def _fit_logistic(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[LogisticRegression, dict[str, Any], int | None]:
    started = time.perf_counter()
    model = LogisticRegression(
        class_weight="balanced", max_iter=500, random_state=SEED, solver="lbfgs"
    ).fit(x_fit, y_fit)
    score = model.predict_proba(x_validation)[:, 1]
    return (
        model,
        {
            "trials": 1,
            "selected": {
                "class_weight": "balanced",
                "solver": "lbfgs",
                "validation_average_precision": float(average_precision_score(y_validation, score)),
                "fit_seconds": time.perf_counter() - started,
            },
        },
        None,
    )


def _fit_xgboost(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[xgb.Booster, dict[str, Any], int | None]:
    configurations = [
        {
            "max_depth": 6,
            "min_child_weight": 2,
            "eta": 0.10,
            "subsample": 0.95,
            "colsample_bytree": 0.9,
        },
        {
            "max_depth": 8,
            "min_child_weight": 4,
            "eta": 0.08,
            "subsample": 0.9,
            "colsample_bytree": 0.85,
        },
        {
            "max_depth": 10,
            "min_child_weight": 8,
            "eta": 0.06,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
        },
        {
            "max_depth": 7,
            "min_child_weight": 6,
            "eta": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 1.0,
        },
    ]
    negative, positive = np.bincount(y_fit.astype(np.int64), minlength=2)
    train = xgb.QuantileDMatrix(x_fit, label=y_fit, max_bin=256)
    validation = xgb.QuantileDMatrix(x_validation, label=y_validation, ref=train, max_bin=256)
    trials: list[dict[str, Any]] = []
    candidates: list[xgb.Booster] = []
    peaks: list[int | None] = []
    for index, specific in enumerate(configurations, start=1):
        parameters: dict[str, Any] = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "device": "cuda",
            "max_bin": 256,
            "scale_pos_weight": float(negative / max(positive, 1)),
            "seed": SEED,
            **specific,
        }
        started = time.perf_counter()
        with GpuMemoryMonitor() as monitor:
            model = xgb.train(
                parameters,
                train,
                num_boost_round=900,
                evals=[(validation, "validation")],
                early_stopping_rounds=60,
                verbose_eval=False,
            )
        score = model.predict(validation)
        trials.append(
            {
                "trial": index,
                "parameters": parameters,
                "best_iteration": model.best_iteration,
                "validation_average_precision": float(average_precision_score(y_validation, score)),
                "fit_seconds": time.perf_counter() - started,
                "peak_vram_bytes": monitor.allocated_bytes,
            }
        )
        candidates.append(model)
        peaks.append(monitor.allocated_bytes)
    best_index = int(np.argmax([row["validation_average_precision"] for row in trials]))
    return (
        candidates[best_index],
        {"trials": trials, "selected": trials[best_index]},
        peaks[best_index],
    )


def _fit_catboost(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[CatBoostClassifier, dict[str, Any], int | None]:
    configurations = [
        {"depth": 6, "learning_rate": 0.10, "l2_leaf_reg": 3.0},
        {"depth": 8, "learning_rate": 0.08, "l2_leaf_reg": 5.0},
        {"depth": 10, "learning_rate": 0.06, "l2_leaf_reg": 8.0},
    ]
    trials: list[dict[str, Any]] = []
    candidates: list[CatBoostClassifier] = []
    peaks: list[int | None] = []
    for index, specific in enumerate(configurations, start=1):
        model = CatBoostClassifier(
            iterations=1000,
            loss_function="Logloss",
            eval_metric="PRAUC:type=Classic",
            task_type="GPU",
            devices="0",
            random_seed=SEED,
            auto_class_weights="Balanced",
            allow_writing_files=False,
            verbose=False,
            **specific,
        )
        started = time.perf_counter()
        with GpuMemoryMonitor() as monitor:
            model.fit(
                x_fit,
                y_fit,
                eval_set=(x_validation, y_validation),
                early_stopping_rounds=60,
                verbose=False,
            )
        score = model.predict_proba(x_validation)[:, 1]
        trials.append(
            {
                "trial": index,
                "parameters": specific,
                "best_iteration": model.get_best_iteration(),
                "validation_average_precision": float(average_precision_score(y_validation, score)),
                "fit_seconds": time.perf_counter() - started,
                "peak_vram_bytes": monitor.allocated_bytes,
            }
        )
        candidates.append(model)
        peaks.append(monitor.allocated_bytes)
    best_index = int(np.argmax([row["validation_average_precision"] for row in trials]))
    return (
        candidates[best_index],
        {"trials": trials, "selected": trials[best_index]},
        peaks[best_index],
    )


def _advanced_configurations(kind: str, feature_count: int) -> list[AdvancedConfig]:
    members = 1 if kind == "ft-transformer" else 16
    return [
        AdvancedConfig(cast(Any, kind), feature_count, members, 128, 2, 0.1, SEED),
        AdvancedConfig(cast(Any, kind), feature_count, members, 192, 3, 0.15, SEED + 1),
        AdvancedConfig(cast(Any, kind), feature_count, members, 96, 3, 0.05, SEED + 2),
    ]


def _fit_advanced(
    name: str,
    kind: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[AdvancedAdapter, dict[str, Any], int]:
    from .v2_models import fit_advanced_cuda

    adapters: list[AdvancedAdapter] = []
    trials: list[dict[str, Any]] = []
    for configuration in _advanced_configurations(kind, x_fit.shape[1]):
        adapter = fit_advanced_cuda(
            name,
            configuration,
            x_fit,
            y_fit,
            x_validation,
            y_validation,
            epochs=16,
            patience=4,
            batch_size=4096,
        )
        adapters.append(adapter)
        trials.append(
            {
                "configuration": asdict(configuration),
                "validation_average_precision": adapter.best_validation_ap,
                "fit_seconds": adapter.fit_seconds,
                "peak_vram_bytes": adapter.peak_vram_bytes,
            }
        )
    best_index = int(np.argmax([row["validation_average_precision"] for row in trials]))
    return (
        adapters[best_index],
        {"trials": trials, "selected": trials[best_index]},
        adapters[best_index].peak_vram_bytes,
    )


def _score_function(kind: str, model: Any) -> Callable[[np.ndarray], np.ndarray]:
    if kind == "logistic" or kind == "catboost":
        return lambda x: cast(np.ndarray, model.predict_proba(x)[:, 1])
    if kind == "xgboost":
        return lambda x: cast(np.ndarray, model.predict(xgb.DMatrix(x)))
    return cast(AdvancedAdapter, model).score


def _save_development_scores(
    paths: Paths,
    model_name: str,
    score: Callable[[np.ndarray], np.ndarray],
    full: np.ndarray,
    roles: dict[str, np.ndarray],
    encoder: dict[str, Any],
) -> dict[str, str]:
    root = paths.runs / "v5/development_scores"
    root.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    for role in ("CALIBRATION", "POLICY", "CANDIDATE_SELECTION"):
        values = np.asarray(score(_edge(full, roles[role], encoder)), dtype=np.float64)
        path = root / f"{model_name}__{role}.npy"
        np.save(path, values)
        result[role] = sha256_file(path)
    return result


def _state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _fit_fixed_student(
    name: str,
    configuration: AdvancedConfig,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    soft_targets: np.ndarray | None,
) -> tuple[AdvancedAdapter, dict[str, Any]]:
    """Train the frozen paired student for exactly the same batches and steps."""
    torch.manual_seed(configuration.seed)
    torch.cuda.manual_seed_all(configuration.seed)
    mean = x_fit.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x_fit.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    normalized = ((x_fit - mean) / scale).astype(np.float32)
    tensors = [torch.from_numpy(normalized), torch.from_numpy(y_fit.astype(np.float32))]
    if soft_targets is not None:
        tensors.append(torch.from_numpy(soft_targets.astype(np.float32)))
    generator = torch.Generator().manual_seed(configuration.seed)
    loader = DataLoader(TensorDataset(*tensors), batch_size=4096, shuffle=True, generator=generator)
    model = _make_model(configuration).cuda()
    initial_hash = _state_hash(model)
    negative, positive = np.bincount(y_fit.astype(np.int64), minlength=2)
    positive_weight = torch.tensor(float(negative / max(positive, 1)), device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    use_bf16 = torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.train()
    temperature = 2.0
    alpha = 0.4
    for _ in range(12):
        for batch in loader:
            batch_x = batch[0].cuda(non_blocking=True)
            batch_y = batch[1].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = _forward(model, configuration.kind, batch_x)
                expanded_y = batch_y[:, None].expand_as(logits) if logits.ndim == 2 else batch_y
                supervised = nn.functional.binary_cross_entropy_with_logits(
                    logits, expanded_y, pos_weight=positive_weight
                )
                if soft_targets is None:
                    loss = supervised
                else:
                    teacher_probability = batch[2].cuda(non_blocking=True).clamp(1e-5, 1 - 1e-5)
                    teacher_logit = torch.logit(teacher_probability) / temperature
                    teacher_soft = torch.sigmoid(teacher_logit)
                    expanded_soft = (
                        teacher_soft[:, None].expand_as(logits)
                        if logits.ndim == 2
                        else teacher_soft
                    )
                    distillation = (
                        nn.functional.binary_cross_entropy_with_logits(
                            logits / temperature, expanded_soft
                        )
                        * temperature**2
                    )
                    loss = (1 - alpha) * supervised + alpha * distillation
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated())
    adapter = AdvancedAdapter(
        name, configuration, model.eval(), mean, scale, fit_seconds, peak, 0.0
    )
    metadata = {
        "configuration": asdict(configuration),
        "initial_state_sha256": initial_hash,
        "epochs": 12,
        "batch_size": 4096,
        "training_steps": 12 * math.ceil(len(x_fit) / 4096),
        "optimizer": "AdamW(lr=0.002,weight_decay=0.0001)",
        "temperature": temperature,
        "distillation_weight": alpha,
        "soft_target_loss": soft_targets is not None,
        "fit_seconds": fit_seconds,
        "peak_vram_bytes": peak,
    }
    return adapter, metadata


def develop_non_tabpfn(paths: Paths) -> dict[str, Any]:
    """Run bounded GPU development without reading LOCKED_FUTURE_V5 outcomes."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU is required; CPU substitution is prohibited")
    freeze = _load_freeze_a(paths)
    full, labels, _, roles, encoder = _load_data(paths)
    x_fit = _edge(full, roles["FIT"], encoder)
    y_fit = labels[roles["FIT"]]
    x_validation = _edge(full, roles["VALIDATION"], encoder)
    y_validation = labels[roles["VALIDATION"]]
    model_root = paths.models / "v5"
    model_root.mkdir(parents=True, exist_ok=True)
    development: dict[str, Any] = {"protocol_id": PROTOCOL_ID, "models": {}}
    resources: dict[str, Any] = {}
    for name, specification in NON_TABPFN_SPECS.items():
        kind = specification["kind"]
        model: Any
        if kind == "logistic":
            model, training, peak = _fit_logistic(x_fit, y_fit, x_validation, y_validation)
        elif kind == "xgboost":
            model, training, peak = _fit_xgboost(x_fit, y_fit, x_validation, y_validation)
        elif kind == "catboost":
            model, training, peak = _fit_catboost(x_fit, y_fit, x_validation, y_validation)
        else:
            model, training, peak = _fit_advanced(
                name, kind, x_fit, y_fit, x_validation, y_validation
            )
        trial_count = (
            len(training["trials"])
            if isinstance(training["trials"], list)
            else int(training["trials"])
        )
        if trial_count > int(freeze["trial_ceilings"][name]):
            raise RuntimeError(f"trial ceiling exceeded: {name}")
        artifact = model_root / f"{name}.{specification['suffix']}"
        if kind == "logistic":
            joblib.dump(model, artifact)
        elif kind == "xgboost" or kind == "catboost":
            model.save_model(artifact)
        else:
            cast(AdvancedAdapter, model).save(artifact)
        score_hashes = _save_development_scores(
            paths, name, _score_function(kind, model), full, roles, encoder
        )
        fit_seconds = float(training["selected"]["fit_seconds"])
        development["models"][name] = {
            "status": "PASS",
            "kind": kind,
            "contract": "IEEE_EDGE",
            "feature_hash": freeze["feature_contract"]["feature_hash"],
            "training": training,
            "artifact": str(artifact),
            "artifact_sha256": sha256_file(artifact),
            "development_score_hashes": score_hashes,
        }
        resources[name] = {
            "fit_seconds": fit_seconds,
            "peak_vram_bytes": peak,
            "peak_vram_method": "not_applicable_cpu"
            if kind == "logistic"
            else (
                "nvidia_smi_incremental_sampling"
                if kind in {"xgboost", "catboost"}
                else "torch_cuda_max_memory_allocated"
            ),
            "artifact_size_bytes": artifact.stat().st_size,
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    teacher_full = np.load(paths.data / "curated/v5/ieee_full_float32.npy", mmap_mode="r")
    teacher_x_fit = np.ascontiguousarray(teacher_full[roles["FIT"]], dtype=np.float32)
    teacher_parameters = dict(freeze["distillation"]["teacher_parameters"])
    negative, positive = np.bincount(y_fit.astype(np.int64), minlength=2)
    teacher_parameters["scale_pos_weight"] = float(negative / max(positive, 1))
    teacher_train = xgb.QuantileDMatrix(teacher_x_fit, label=y_fit, max_bin=256)
    started = time.perf_counter()
    with GpuMemoryMonitor() as teacher_monitor:
        teacher = xgb.train(
            teacher_parameters,
            teacher_train,
            num_boost_round=int(freeze["distillation"]["teacher_num_boost_round"]),
            verbose_eval=False,
        )
    teacher_fit_seconds = time.perf_counter() - started
    teacher_model_path = model_root / "v5_distillation_teacher_xgboost_full.ubj"
    teacher.save_model(teacher_model_path)
    teacher_raw = teacher.predict(xgb.DMatrix(teacher_x_fit))
    teacher_soft = np.asarray(teacher_raw, dtype=np.float64)
    teacher_freeze = {
        "freeze": "V5_DISTILLATION_TEACHER_BEFORE_STUDENT_TRAINING",
        "protocol_id": PROTOCOL_ID,
        "frozen_at": utc_now(),
        "teacher_model_path": str(teacher_model_path),
        "teacher_model_sha256": sha256_file(teacher_model_path),
        "teacher_contract": "IEEE_FULL",
        "teacher_use": "DISTILLATION_ONLY_NOT_FULL_UPPER_BOUND",
        "teacher_parameters": teacher_parameters,
        "teacher_num_boost_round": freeze["distillation"]["teacher_num_boost_round"],
        "training_rows": len(roles["FIT"]),
        "training_index_sha256": sha256_json(roles["FIT"].tolist()),
        "full_matrix_sha256": freeze["preprocessing"]["full_matrix_sha256"],
        "validation_selection": False,
        "student_training_started_before_freeze": False,
    }
    teacher_freeze_path = paths.repo / "FREEZE_MANIFEST_V5_DISTILLATION_TEACHER.json"
    write_json(teacher_freeze_path, teacher_freeze)
    resources["v5_distillation_teacher_xgboost_full"] = {
        "fit_seconds": teacher_fit_seconds,
        "peak_vram_bytes": teacher_monitor.allocated_bytes,
        "peak_vram_method": "nvidia_smi_incremental_sampling",
        "artifact_size_bytes": teacher_model_path.stat().st_size,
    }
    del teacher, teacher_train, teacher_x_fit, teacher_full
    gc.collect()
    torch.cuda.empty_cache()
    distill_configuration = AdvancedConfig("tabm-mini", 14, 16, 128, 2, 0.1, DISTILL_SEED)
    paired: dict[str, Any] = {}
    initial_hashes: list[str] = []
    for name, soft in zip(DISTILL_MODELS, (None, teacher_soft), strict=True):
        adapter, training = _fit_fixed_student(name, distill_configuration, x_fit, y_fit, soft)
        initial_hashes.append(training["initial_state_sha256"])
        artifact = model_root / f"{name}.pt"
        adapter.save(artifact)
        score_hashes = _save_development_scores(paths, name, adapter.score, full, roles, encoder)
        paired[name] = {
            "status": "PASS",
            "kind": "tabm-mini",
            "contract": "IEEE_EDGE",
            "feature_hash": freeze["feature_contract"]["feature_hash"],
            "training": training,
            "artifact": str(artifact),
            "artifact_sha256": sha256_file(artifact),
            "development_score_hashes": score_hashes,
        }
        resources[name] = {
            "fit_seconds": training["fit_seconds"],
            "peak_vram_bytes": training["peak_vram_bytes"],
            "peak_vram_method": "torch_cuda_max_memory_allocated",
            "artifact_size_bytes": artifact.stat().st_size,
        }
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
    if len(set(initial_hashes)) != 1:
        raise RuntimeError("distillation paired students did not share initialization")
    development["distillation"] = {
        "teacher_model_sha256": sha256_file(teacher_model_path),
        "teacher_model_path": str(teacher_model_path),
        "teacher_freeze_path": str(teacher_freeze_path),
        "teacher_freeze_sha256": sha256_file(teacher_freeze_path),
        "teacher_fit_soft_target_sha256": sha256_json(teacher_soft.tolist()),
        "paired_models": paired,
        "same_initial_state_sha256": initial_hashes[0],
        "only_intended_difference": "teacher_soft_target_loss",
    }
    write_json(paths.repo / "artifacts/v5/DEVELOPMENT_RESULTS.json", development)
    write_json(paths.repo / "artifacts/v5/MODEL_RESOURCES_DEVELOPMENT.json", resources)
    return development


def _policy_alias(name: str) -> str:
    return f"tabm_foundation_{name}" if name == "tabpfn3_edge" else name


def freeze_b(paths: Paths) -> dict[str, Any]:
    """Select model-specific policies and freeze every artifact before readout."""
    freeze_a_path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json"
    freeze = _load_freeze_a(paths)
    development = json.loads((paths.repo / "artifacts/v5/DEVELOPMENT_RESULTS.json").read_text())
    tabpfn = json.loads((paths.repo / "artifacts/v5/TABPFN3_DEVELOPMENT.json").read_text())
    _, labels, _, roles, _ = _load_data(paths)
    model_records = dict(development["models"])
    model_records["tabpfn3_edge"] = tabpfn
    model_records.update(development["distillation"]["paired_models"])
    score_root = paths.runs / "v5/development_scores"
    policy_root = paths.models / "v5/policies"
    policy_root.mkdir(parents=True, exist_ok=True)
    policies: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    for name, record in model_records.items():
        for role, expected in record["development_score_hashes"].items():
            if sha256_file(score_root / f"{name}__{role}.npy") != expected:
                raise RuntimeError(f"development score drift: {name}/{role}")
        calibration_score = np.load(score_root / f"{name}__CALIBRATION.npy")
        policy_score = np.load(score_root / f"{name}__POLICY.npy")
        candidate_score = np.load(score_root / f"{name}__CANDIDATE_SELECTION.npy")
        bundle, calibration_candidates = fit_model_policy(
            _policy_alias(name),
            calibration_score,
            labels[roles["CALIBRATION"]],
            policy_score,
            labels[roles["POLICY"]],
            FRICTION_BUDGETS,
        )
        bundle.model_name = name
        calibrated_policy = bundle.transform(policy_score)
        legitimate = labels[roles["POLICY"]] == 0
        frontier: list[dict[str, Any]] = []
        utilization: list[float] = []
        for budget, threshold in sorted(bundle.thresholds.items()):
            allowed = int(np.floor(budget * legitimate.sum()))
            used = int((calibrated_policy[legitimate] >= threshold).sum())
            value = used / allowed if allowed else 1.0
            utilization.append(value)
            frontier.append(
                {
                    "budget": budget,
                    "budget_allowed_legitimate": allowed,
                    "budget_used_legitimate": used,
                    "budget_utilization": value,
                    **policy_metrics(labels[roles["POLICY"]], calibrated_policy, threshold),
                }
            )
        if min(utilization) < freeze["calibration"]["anti_collapse_minimum_budget_utilization"]:
            raise RuntimeError(f"policy utilization guardrail failed: {name}")
        policy_path = policy_root / f"{name}.joblib"
        joblib.dump(bundle, policy_path)
        candidate_metrics = classification_metrics(
            labels[roles["CANDIDATE_SELECTION"]], bundle.transform(candidate_score)
        ).to_dict()
        policies[name] = {
            "calibrator": bundle.calibrator.method,
            "calibrator_candidates": calibration_candidates,
            "thresholds": {str(key): value for key, value in bundle.thresholds.items()},
            "policy_frontier": frontier,
            "minimum_budget_utilization": min(utilization),
            "qualified": True,
            "policy_artifact": str(policy_path),
            "policy_artifact_sha256": sha256_file(policy_path),
        }
        candidates.append(
            {
                "model": name,
                "contract": "IEEE_EDGE",
                "calibrator": bundle.calibrator.method,
                **candidate_metrics,
            }
        )
    write_json(paths.repo / "artifacts/v5/POLICY_QUALIFICATION.json", policies)
    write_json(paths.repo / "artifacts/v5/CANDIDATE_SELECTION_RESULTS.json", candidates)
    all_model_artifacts: dict[str, Any] = {}
    for name, record in model_records.items():
        all_model_artifacts[name] = {
            "path": record["artifact"],
            "sha256": record["artifact_sha256"],
            "kind": record.get("kind", "tabpfn3"),
            "contract": "IEEE_EDGE",
            "feature_hash": freeze["feature_contract"]["feature_hash"],
        }
    all_model_artifacts["tabpfn3_edge"]["checkpoint_sha256"] = freeze["tabpfn"]["checkpoint_sha256"]
    teacher_record = development["distillation"]
    teacher_path = Path(teacher_record["teacher_model_path"])
    teacher_freeze_path = Path(teacher_record["teacher_freeze_path"])
    if sha256_file(teacher_path) != teacher_record["teacher_model_sha256"]:
        raise RuntimeError("distillation teacher model drift before Freeze B")
    if sha256_file(teacher_freeze_path) != teacher_record["teacher_freeze_sha256"]:
        raise RuntimeError("distillation teacher freeze drift before Freeze B")
    freeze_final: dict[str, Any] = {
        "freeze": "B_V5_FINALIST_LOCKED_READOUT_GATE",
        "protocol_id": PROTOCOL_ID,
        "frozen_at": utc_now(),
        "freeze_a_sha256": sha256_file(freeze_a_path),
        "feature_hash": freeze["feature_contract"]["feature_hash"],
        "final_comparison_set": list(MODELS),
        "distillation_pair": list(DISTILL_MODELS),
        "selected_model_configs": {
            name: record.get("training", record.get("configuration"))
            for name, record in model_records.items()
        },
        "model_artifacts": all_model_artifacts,
        "policy_bundles": {
            name: {
                "path": record["policy_artifact"],
                "sha256": record["policy_artifact_sha256"],
                "calibrator": record["calibrator"],
                "thresholds": record["thresholds"],
            }
            for name, record in policies.items()
        },
        "tabpfn": {
            "checkpoint_sha256": freeze["tabpfn"]["checkpoint_sha256"],
            "qualification_sha256": freeze["tabpfn"]["qualification_sha256"],
            "environment_package_inventory_sha256": json.loads(
                (paths.repo / "artifacts/v5/TABPFN3_QUALIFICATION.json").read_text()
            )["package"]["environment_package_inventory_sha256"],
            "weight_license_accepted": True,
            "non_commercial": True,
            "ignore_pretraining_limits": False,
        },
        "distillation_configuration": {
            **freeze["distillation"],
            "teacher_model_path": str(teacher_path),
            "teacher_model_sha256": teacher_record["teacher_model_sha256"],
            "teacher_freeze_path": str(teacher_freeze_path),
            "teacher_freeze_sha256": teacher_record["teacher_freeze_sha256"],
        },
        "bootstrap_specification": freeze["statistics"],
        "candidate_selection_sha256": sha256_file(
            paths.repo / "artifacts/v5/CANDIDATE_SELECTION_RESULTS.json"
        ),
        "policy_qualification_sha256": sha256_file(
            paths.repo / "artifacts/v5/POLICY_QUALIFICATION.json"
        ),
        "full_reference": freeze["full_upper_bound"],
        "locked_predictions_generated_before_freeze": False,
        "locked_readout_authorized": True,
    }
    write_json(paths.repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json", freeze_final)
    return freeze_final


def _load_non_tabpfn(
    name: str, record: dict[str, Any]
) -> tuple[Callable[[np.ndarray], np.ndarray], Any, str]:
    path = Path(record["path"])
    kind = record["kind"]
    if kind == "logistic":
        model = joblib.load(path)
        return lambda x: model.predict_proba(x)[:, 1], model, "sklearn_cpu"
    if kind == "xgboost":
        model = xgb.Booster()
        model.load_model(path)
        return lambda x: model.predict(xgb.DMatrix(x)), model, "xgboost_cuda_dmatrix"
    if kind == "catboost":
        model = CatBoostClassifier()
        model.load_model(path)
        return lambda x: model.predict_proba(x)[:, 1], model, "catboost_gpu_model"
    model = AdvancedAdapter.load(path, device="cuda")
    return model.score, model, "torch_cuda"


def locked_predict_non_tabpfn(paths: Paths) -> dict[str, Any]:
    """Persist raw locked scores after Freeze B without inspecting labels."""
    freeze_b_path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json"
    freeze_b = json.loads(freeze_b_path.read_text())
    if not freeze_b.get("locked_readout_authorized"):
        raise RuntimeError("Freeze B does not authorize locked readout")
    full, _, _, roles, encoder = _load_data(paths)
    locked_edge = _edge(full, roles["LOCKED_FUTURE_V5"], encoder)
    root = paths.runs / "v5/locked_raw"
    root.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {}
    for name in (*NON_TABPFN_SPECS, *DISTILL_MODELS):
        artifact = freeze_b["model_artifacts"][name]
        if sha256_file(Path(artifact["path"])) != artifact["sha256"]:
            raise RuntimeError(f"frozen model drift: {name}")
        score, model, inference_path = _load_non_tabpfn(name, artifact)
        started = time.perf_counter()
        values = np.asarray(score(locked_edge), dtype=np.float64)
        if inference_path == "torch_cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        prediction_path = root / f"{name}.npy"
        np.save(prediction_path, values)
        records[name] = {
            "path": str(prediction_path),
            "sha256": sha256_file(prediction_path),
            "rows": len(values),
            "inference_seconds": seconds,
            "inference_rows_per_second": len(values) / seconds,
            "inference_path": inference_path,
            "metrics_computed": False,
        }
        del model, score, values
        gc.collect()
        torch.cuda.empty_cache()
    result = {
        "protocol_id": PROTOCOL_ID,
        "role": "LOCKED_FUTURE_V5",
        "freeze_b_sha256": sha256_file(freeze_b_path),
        "predictions": records,
    }
    write_json(paths.repo / "artifacts/v5/NON_TABPFN_LOCKED_PREDICTIONS.json", result)
    return result


def _all_pairwise_statistics(
    transaction_dt: np.ndarray,
    labels: np.ndarray,
    names: tuple[str, ...],
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """Compute all frozen paired contrasts from one shared set of resamples."""
    order = np.argsort(transaction_dt, kind="stable")
    blocks = [part for part in np.array_split(order, 24) if len(part)]
    rng = np.random.default_rng(SEED)
    pairs = [(left, right) for index, left in enumerate(names) for right in names[index + 1 :]]
    samples: dict[tuple[str, str], dict[str, list[float]]] = {
        pair: {"average_precision": [], "capture": [], "recall": []} for pair in pairs
    }
    for _ in range(1000):
        indices = np.concatenate(
            [blocks[index] for index in rng.integers(0, len(blocks), len(blocks))]
        )
        y = labels[indices]
        if len(np.unique(y)) < 2:
            continue
        fraud = y == 1
        replicate: dict[str, dict[str, float]] = {}
        for name in names:
            values = scores[name][indices]
            replicate[name] = {
                "average_precision": float(average_precision_score(y, values)),
                "recall": recall_at_fpr(y, values),
                "capture": float((values[fraud] >= thresholds[name]).mean()),
            }
        for left, right in pairs:
            for metric in ("average_precision", "recall", "capture"):
                samples[(left, right)][metric].append(
                    replicate[left][metric] - replicate[right][metric]
                )
    fraud = labels == 1
    point: dict[str, dict[str, float]] = {
        name: {
            "average_precision": float(average_precision_score(labels, scores[name])),
            "recall": recall_at_fpr(labels, scores[name]),
            "capture": float((scores[name][fraud] >= thresholds[name]).mean()),
        }
        for name in names
    }

    def interval(values: list[float], estimate: float) -> dict[str, float]:
        return {
            "estimate": estimate,
            "ci_low": float(np.quantile(values, 0.025)),
            "ci_high": float(np.quantile(values, 0.975)),
        }

    result: dict[str, dict[str, Any]] = {}
    for left, right in pairs:
        pair_samples = samples[(left, right)]
        result[f"{left}__minus__{right}"] = {
            "method": "paired contiguous TransactionDT block bootstrap",
            "block_count": len(blocks),
            "replicates": len(pair_samples["average_precision"]),
            "average_precision_difference": interval(
                pair_samples["average_precision"],
                point[left]["average_precision"] - point[right]["average_precision"],
            ),
            "capture_at_1pct_difference": interval(
                pair_samples["capture"], point[left]["capture"] - point[right]["capture"]
            ),
            "recall_at_1pct_fpr_difference": interval(
                pair_samples["recall"], point[left]["recall"] - point[right]["recall"]
            ),
        }
    return result


def _oriented_pair(
    pairwise: dict[str, dict[str, Any]], candidate: str, baseline: str
) -> dict[str, Any]:
    direct = f"{candidate}__minus__{baseline}"
    if direct in pairwise:
        return pairwise[direct]
    reverse = pairwise[f"{baseline}__minus__{candidate}"]
    result: dict[str, Any] = {
        "method": reverse["method"],
        "block_count": reverse["block_count"],
        "replicates": reverse["replicates"],
    }
    for metric in (
        "average_precision_difference",
        "capture_at_1pct_difference",
        "recall_at_1pct_fpr_difference",
    ):
        values = reverse[metric]
        result[metric] = {
            "estimate": -values["estimate"],
            "ci_low": -values["ci_high"],
            "ci_high": -values["ci_low"],
        }
    return result


def finalize(paths: Paths) -> dict[str, Any]:
    """Validate frozen predictions, compute outcomes, and derive separate conclusions."""
    freeze_b_path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json"
    freeze_b = json.loads(freeze_b_path.read_text())
    freeze_b_hash = sha256_file(freeze_b_path)
    non_tab = json.loads(
        (paths.repo / "artifacts/v5/NON_TABPFN_LOCKED_PREDICTIONS.json").read_text()
    )
    tab = json.loads((paths.repo / "artifacts/v5/TABPFN3_LOCKED_PREDICTION.json").read_text())
    if non_tab["freeze_b_sha256"] != freeze_b_hash or tab["freeze_b_sha256"] != freeze_b_hash:
        raise RuntimeError("locked predictions are not bound to current Freeze B")
    raw_records = dict(non_tab["predictions"])
    raw_records["tabpfn3_edge"] = {
        "path": tab["raw_prediction_path"],
        "sha256": tab["raw_prediction_sha256"],
        **tab["resource"],
    }
    full, labels_all, dt_all, roles, _ = _load_data(paths)
    del full
    locked_index = roles["LOCKED_FUTURE_V5"]
    labels = labels_all[locked_index]
    transaction_dt = dt_all[locked_index]
    prediction_root = paths.runs / "v5/locked_predictions"
    prediction_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    calibrated: dict[str, np.ndarray] = {}
    for name in (*MODELS, *DISTILL_MODELS):
        raw_record = raw_records[name]
        raw_path = Path(raw_record["path"])
        if sha256_file(raw_path) != raw_record["sha256"]:
            raise RuntimeError(f"locked raw prediction drift: {name}")
        policy_record = freeze_b["policy_bundles"][name]
        if sha256_file(Path(policy_record["path"])) != policy_record["sha256"]:
            raise RuntimeError(f"frozen policy drift: {name}")
        raw = np.load(raw_path)
        bundle = cast(ModelPolicyBundle, joblib.load(policy_record["path"]))
        score = bundle.transform(raw)
        calibrated[name] = score
        prediction_path = prediction_root / f"{name}.npz"
        np.savez_compressed(
            prediction_path, row_index=locked_index, raw_score=raw, calibrated_score=score
        )
        slices: list[dict[str, Any]] = []
        for slice_index, local in enumerate(np.array_split(np.argsort(transaction_dt), 8)):
            slices.append(
                {
                    "slice": slice_index,
                    "transaction_dt_min": int(transaction_dt[local].min()),
                    "transaction_dt_max": int(transaction_dt[local].max()),
                    **classification_metrics(labels[local], score[local]).to_dict(),
                }
            )
        results[name] = {
            "model": name,
            "contract": "IEEE_EDGE",
            "feature_hash": freeze_b["feature_hash"],
            "calibrator": bundle.calibrator.method,
            "metrics": classification_metrics(labels, score).to_dict(),
            "matched_friction": {
                str(budget): policy_metrics(labels, score, bundle.thresholds[budget])
                for budget in FRICTION_BUDGETS
            },
            "temporal_slices": slices,
            "prediction_artifact": str(prediction_path),
            "prediction_sha256": sha256_file(prediction_path),
            "prediction_role": "LOCKED_FUTURE_V5",
            "freeze_b_sha256": freeze_b_hash,
        }
    statistical_names = (*MODELS, *DISTILL_MODELS)
    all_pairwise = _all_pairwise_statistics(
        transaction_dt,
        labels,
        statistical_names,
        calibrated,
        {
            name: float(freeze_b["policy_bundles"][name]["thresholds"]["0.01"])
            for name in statistical_names
        },
    )
    pairwise = {
        key: value
        for key, value in all_pairwise.items()
        if key.split("__minus__")[0] in MODELS and key.split("__minus__")[1] in MODELS
    }
    ranking = sorted(
        MODELS, key=lambda name: results[name]["metrics"]["average_precision"], reverse=True
    )
    leader, runner_up = ranking[:2]
    leader_interval = _oriented_pair(pairwise, leader, runner_up)["average_precision_difference"]
    mapping = {
        "xgboost_edge": "FAVOR_XGBOOST_EDGE",
        "catboost_edge": "FAVOR_CATBOOST_EDGE",
        "tabm_edge": "FAVOR_TABM_EDGE",
        "tabm_mini_edge": "FAVOR_TABM_MINI_EDGE",
        "ft_transformer_edge": "FAVOR_FT_TRANSFORMER_EDGE",
        "tabpfn3_edge": "FAVOR_TABPFN_EDGE",
    }
    edge_decision = (
        mapping.get(leader, "INCONCLUSIVE_EDGE")
        if leader_interval["ci_low"] > 0
        else "INCONCLUSIVE_EDGE"
    )
    distillation_statistics = _oriented_pair(
        all_pairwise, "tabm_mini_edge_distilled", "tabm_mini_edge_plain"
    )
    distill_interval = distillation_statistics["average_precision_difference"]
    if distill_interval["ci_low"] > 0:
        distill_decision = "SUPPORTED_POSITIVE_DISTILLATION"
    elif distill_interval["ci_high"] < 0:
        distill_decision = "SUPPORTED_NEGATIVE_DISTILLATION"
    else:
        distill_decision = "INCONCLUSIVE_DISTILLATION"
    v4_locked_path = paths.repo / "artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json"
    if sha256_file(v4_locked_path) != freeze_b["full_reference"]["source_artifact_sha256"]:
        raise RuntimeError("immutable v4 FULL reference artifact drift")
    v4_locked = json.loads(v4_locked_path.read_text())
    v4_full = v4_locked["results"]["B2_XGBOOST_CUDA_IEEE_FULL"]
    full_reference = {
        "model": "immutable_v4_xgboost_full_reference",
        "contract": "IEEE_FULL",
        "model_retrained": False,
        "aligned_v5_locked_cohort": False,
        "source_protocol": v4_locked["protocol_id"],
        "source_role": v4_locked["role"],
        "metrics": v4_full["metrics"],
        "matched_friction": v4_full["matched_friction"],
        "prediction_sha256": v4_full["prediction_sha256"],
        "not_part_of_controlled_edge_ranking": True,
        "descriptive_average_precision_gap_full_v4_minus_best_edge_v5": float(
            v4_full["metrics"]["average_precision"]
        )
        - float(results[leader]["metrics"]["average_precision"]),
        "gap_interpretation": (
            "descriptive information-budget and protocol gap; cohorts differ and no paired "
            "causal feature-ablation claim is made"
        ),
    }
    tabpfn_comparison = _oriented_pair(pairwise, "tabpfn3_edge", "xgboost_edge")
    final: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "read_at": utc_now(),
        "freeze_b_sha256": freeze_b_hash,
        "role": "LOCKED_FUTURE_V5",
        "rows": len(labels),
        "evidence_class": "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
        "results": results,
        "ranking_by_average_precision": ranking,
        "paired_statistics": pairwise,
        "leader_vs_runner_up": {
            "leader": leader,
            "runner_up": runner_up,
            "average_precision_difference": leader_interval,
        },
        "best_controlled_edge_model": leader,
        "best_controlled_edge_decision": edge_decision,
        "tabpfn_foundation_baseline": {
            "rank": ranking.index("tabpfn3_edge") + 1,
            "metrics": results["tabpfn3_edge"]["metrics"],
            "comparison_vs_xgboost_edge": tabpfn_comparison,
            "non_commercial": True,
        },
        "distillation": {
            "statistics": distillation_statistics,
            "decision": distill_decision,
        },
        "full_vs_edge_information_gap": full_reference,
    }
    write_json(paths.repo / "artifacts/v5/CONTROLLED_EDGE_RESULTS.json", final)
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--develop-non-tabpfn", action="store_true")
    group.add_argument("--freeze-b", action="store_true")
    group.add_argument("--locked-predict-non-tabpfn", action="store_true")
    group.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    paths = Paths.from_environment()
    if args.develop_non_tabpfn:
        result = develop_non_tabpfn(paths)
    elif args.freeze_b:
        result = freeze_b(paths)
    elif args.locked_predict_non_tabpfn:
        result = locked_predict_non_tabpfn(paths)
    else:
        result = finalize(paths)
    print(json.dumps({"protocol_id": PROTOCOL_ID, "status": "PASS", "keys": sorted(result)}))


if __name__ == "__main__":
    main()
