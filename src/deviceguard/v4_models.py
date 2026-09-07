"""Development, final freeze, and locked IEEE-CIS evaluation for DeviceGuard v4."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import polars as pl
import torch
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .config import Paths
from .governance import sha256_file, utc_now, write_json
from .metrics import classification_metrics, policy_metrics
from .v2_models import AdvancedAdapter, AdvancedConfig, fit_advanced_cuda
from .v2_policy import ModelPolicyBundle, fit_model_policy
from .v4_data import FRICTION_BUDGETS, PROTOCOL_ID, ROLE_NAMES

SEED = 20260907
MODEL_SPECS = {
    "R0_RULES_IEEE_MIN": {"contract": "IEEE_MIN", "kind": "rules"},
    "B1_LOGISTIC_IEEE_MIN": {"contract": "IEEE_MIN", "kind": "logistic"},
    "B2_XGBOOST_CUDA_IEEE_FULL": {"contract": "IEEE_FULL", "kind": "xgboost"},
    "B3_CATBOOST_GPU_IEEE_FULL": {"contract": "IEEE_FULL", "kind": "catboost"},
    "M6_TABM_IEEE_EDGE": {"contract": "IEEE_EDGE", "kind": "tabm"},
    "M7_TABM_MINI_IEEE_EDGE": {"contract": "IEEE_EDGE", "kind": "tabm-mini"},
    "M8_FT_TRANSFORMER_IEEE_EDGE": {"contract": "IEEE_EDGE", "kind": "ft-transformer"},
}


@dataclass
class ResourceRecord:
    fit_seconds: float
    peak_vram_bytes: int | None
    peak_vram_method: str
    artifact_size_bytes: int
    inference_seconds: float | None = None
    inference_rows: int | None = None
    inference_path: str | None = None


class GpuMemoryMonitor:
    """Best-effort external NVML sampling for non-PyTorch GPU learners."""

    def __init__(self) -> None:
        self.baseline_mib = self._read()
        self.peak_mib = self.baseline_mib
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _read() -> int:
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return int(output.strip().splitlines()[0])
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            return 0

    def _run(self) -> None:
        while not self._stop.wait(0.2):
            self.peak_mib = max(self.peak_mib, self._read())

    def __enter__(self) -> GpuMemoryMonitor:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def allocated_bytes(self) -> int | None:
        if self.peak_mib <= 0:
            return None
        return max(0, self.peak_mib - self.baseline_mib) * 1024**2


def _load_freeze_a(paths: Paths) -> dict[str, Any]:
    freeze_path = paths.repo / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json"
    if not freeze_path.is_file():
        raise RuntimeError("Freeze A is required before development")
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("locked_future") != "NO_MODEL_PREDICTIONS_OR_METRICS_BEFORE_FREEZE_B":
        raise RuntimeError("Freeze A locked-readout gate is absent")
    return cast(dict[str, Any], freeze)


def _matrix_paths(paths: Paths) -> tuple[Path, Path, Path]:
    root = paths.data / "curated/v4"
    return root / "ieee_full_float32.npy", root / "labels.npy", root / "transaction_dt.npy"


def build_fit_safe_matrix(paths: Paths, freeze: dict[str, Any]) -> dict[str, Any]:
    """Create one FULL matrix using FIT-only medians and category maps."""
    matrix_path, labels_path, dt_path = _matrix_paths(paths)
    metadata_path = paths.data / "curated/v4/encoder.json"
    if all(path.exists() for path in (matrix_path, labels_path, dt_path, metadata_path)):
        metadata = json.loads(metadata_path.read_text())
        if metadata["freeze_a_sha256"] == sha256_file(
            paths.repo / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json"
        ):
            return cast(dict[str, Any], metadata)

    root = matrix_path.parent
    root.mkdir(parents=True, exist_ok=True)
    validated = paths.data / "validated/v4"
    full_features = freeze["feature_contracts"]["IEEE_FULL"]
    tx_schema = pl.scan_parquet(validated / "train_transaction.parquet").collect_schema()
    tx_features = [name for name in full_features if name in tx_schema]
    id_features = [name for name in full_features if name not in tx_schema]
    tx = pl.scan_parquet(validated / "train_transaction.parquet").select(
        ["TransactionID", "TransactionDT", "isFraud", *tx_features]
    )
    if id_features:
        ident = pl.scan_parquet(validated / "train_identity.parquet").select(
            ["TransactionID", *id_features]
        )
        frame = tx.join(ident, on="TransactionID", how="left").collect(engine="streaming")
    else:
        frame = tx.collect(engine="streaming")
    roles = pl.read_parquet(validated / "ieee_cis_roles.parquet")["role"].to_numpy()
    fit_mask = roles == "FIT"
    output = np.lib.format.open_memmap(  # type: ignore[no-untyped-call]
        matrix_path, mode="w+", dtype=np.float32, shape=(frame.height, len(full_features))
    )
    encoders: dict[str, Any] = {}
    for column_index, name in enumerate(full_features):
        series = frame[name]
        if series.dtype == pl.String:
            fit_values = sorted(
                str(value) for value in series.filter(pl.Series(fit_mask)).drop_nulls().unique()
            )
            mapping = {value: index + 1 for index, value in enumerate(fit_values)}
            encoded = (
                series.replace_strict(mapping, default=0, return_dtype=pl.Int32)
                .cast(pl.Float32)
                .to_numpy()
            )
            output[:, column_index] = encoded
            encoders[name] = {
                "kind": "fit_only_ordinal",
                "unknown_code": 0,
                "mapping": mapping,
            }
        else:
            fit_series = series.filter(pl.Series(fit_mask))
            median = fit_series.median()
            fill = float(median) if median is not None and np.isfinite(float(median)) else 0.0
            encoded = series.cast(pl.Float32).fill_null(fill).fill_nan(fill).to_numpy()
            output[:, column_index] = encoded
            encoders[name] = {"kind": "fit_only_median", "fill": fill}
    output.flush()
    np.save(labels_path, frame["isFraud"].to_numpy().astype(np.int8))
    np.save(dt_path, frame["TransactionDT"].to_numpy().astype(np.int64))
    del output, frame
    gc.collect()
    contract_indices = {
        contract: [full_features.index(name) for name in names]
        for contract, names in freeze["feature_contracts"].items()
    }
    metadata = {
        "protocol_id": PROTOCOL_ID,
        "created_at": utc_now(),
        "freeze_a_sha256": sha256_file(paths.repo / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json"),
        "matrix_path": str(matrix_path),
        "matrix_shape": [freeze["roles"][name]["row_count"] for name in ROLE_NAMES],
        "full_shape": [590_540, len(full_features)],
        "full_features": full_features,
        "contract_indices": contract_indices,
        "encoders": encoders,
        "fit_only": True,
        "matrix_sha256": sha256_file(matrix_path),
        "labels_sha256": sha256_file(labels_path),
        "transaction_dt_sha256": sha256_file(dt_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def _role_indices(paths: Paths) -> dict[str, np.ndarray]:
    roles = pl.read_parquet(paths.data / "validated/v4/ieee_cis_roles.parquet")["role"].to_numpy()
    return {name: np.flatnonzero(roles == name) for name in ROLE_NAMES}


def _contract_matrix(full: np.ndarray, indices: np.ndarray, columns: list[int]) -> np.ndarray:
    return np.ascontiguousarray(full[indices][:, columns], dtype=np.float32)


def _save_development_scores(
    run_root: Path,
    model_name: str,
    score_fn: Callable[[np.ndarray], np.ndarray],
    full: np.ndarray,
    role_indices: dict[str, np.ndarray],
    columns: list[int],
) -> dict[str, str]:
    score_dir = run_root / "development_scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for role in ("CALIBRATION", "POLICY", "CANDIDATE_SELECTION"):
        matrix = _contract_matrix(full, role_indices[role], columns)
        scores = np.asarray(score_fn(matrix), dtype=np.float64)
        path = score_dir / f"{model_name}__{role}.npy"
        np.save(path, scores)
        hashes[role] = sha256_file(path)
        del matrix, scores
    return hashes


def _rules_score(x: np.ndarray) -> np.ndarray:
    amount = np.maximum(x[:, 0], 0)
    return 1.0 - np.exp(-np.log1p(amount) / 8.0)


def _fit_logistic(
    x_fit: np.ndarray, y_fit: np.ndarray, x_validation: np.ndarray, y_validation: np.ndarray
) -> tuple[LogisticRegression, dict[str, Any]]:
    started = time.perf_counter()
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=500,
        random_state=SEED,
        solver="lbfgs",
    ).fit(x_fit, y_fit)
    seconds = time.perf_counter() - started
    score = model.predict_proba(x_validation)[:, 1]
    return model, {
        "validation_average_precision": float(average_precision_score(y_validation, score)),
        "fit_seconds": seconds,
        "trials": 1,
    }


def _fit_xgboost(
    x_fit: np.ndarray, y_fit: np.ndarray, x_validation: np.ndarray, y_validation: np.ndarray
) -> tuple[xgb.Booster, dict[str, Any], int | None]:
    configs = [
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
            "max_depth": 6,
            "min_child_weight": 2,
            "eta": 0.10,
            "subsample": 0.95,
            "colsample_bytree": 0.9,
        },
    ]
    negative, positive = np.bincount(y_fit.astype(np.int64), minlength=2)
    train = xgb.QuantileDMatrix(x_fit, label=y_fit, max_bin=256)
    validation = xgb.QuantileDMatrix(x_validation, label=y_validation, ref=train, max_bin=256)
    trials: list[dict[str, Any]] = []
    best: xgb.Booster | None = None
    best_ap = -1.0
    peak: int | None = None
    for trial, specific in enumerate(configs, start=1):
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
            booster = xgb.train(
                parameters,
                train,
                num_boost_round=900,
                evals=[(validation, "validation")],
                early_stopping_rounds=60,
                verbose_eval=False,
            )
        seconds = time.perf_counter() - started
        score = booster.predict(validation)
        ap = float(average_precision_score(y_validation, score))
        trials.append(
            {
                "trial": trial,
                "parameters": parameters,
                "best_iteration": booster.best_iteration,
                "validation_average_precision": ap,
                "fit_seconds": seconds,
                "peak_vram_bytes": monitor.allocated_bytes,
            }
        )
        if ap > best_ap:
            best_ap = ap
            best = booster
            peak = monitor.allocated_bytes
    if best is None:
        raise RuntimeError("XGBoost CUDA produced no candidate")
    selected = max(trials, key=lambda row: row["validation_average_precision"])
    return best, {"trials": trials, "selected": selected}, peak


def _fit_catboost(
    x_fit: np.ndarray, y_fit: np.ndarray, x_validation: np.ndarray, y_validation: np.ndarray
) -> tuple[CatBoostClassifier, dict[str, Any], int | None]:
    configs = [
        {"depth": 8, "learning_rate": 0.08, "l2_leaf_reg": 5.0},
        {"depth": 10, "learning_rate": 0.06, "l2_leaf_reg": 8.0},
    ]
    trials: list[dict[str, Any]] = []
    best: CatBoostClassifier | None = None
    best_ap = -1.0
    peak: int | None = None
    for trial, specific in enumerate(configs, start=1):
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
        seconds = time.perf_counter() - started
        score = model.predict_proba(x_validation)[:, 1]
        ap = float(average_precision_score(y_validation, score))
        trials.append(
            {
                "trial": trial,
                "parameters": specific,
                "best_iteration": model.get_best_iteration(),
                "validation_average_precision": ap,
                "fit_seconds": seconds,
                "peak_vram_bytes": monitor.allocated_bytes,
            }
        )
        if ap > best_ap:
            best_ap = ap
            best = model
            peak = monitor.allocated_bytes
    if best is None:
        raise RuntimeError("CatBoost GPU produced no candidate")
    selected = max(trials, key=lambda row: row["validation_average_precision"])
    return best, {"trials": trials, "selected": selected}, peak


def _advanced_configs(kind: str, feature_count: int) -> list[AdvancedConfig]:
    if kind == "tabm":
        return [
            AdvancedConfig("tabm", feature_count, 16, 128, 2, 0.1, SEED),
            AdvancedConfig("tabm", feature_count, 24, 192, 3, 0.15, SEED + 1),
        ]
    if kind == "tabm-mini":
        return [
            AdvancedConfig("tabm-mini", feature_count, 16, 128, 2, 0.1, SEED),
            AdvancedConfig("tabm-mini", feature_count, 24, 192, 3, 0.15, SEED + 1),
        ]
    return [
        AdvancedConfig("ft-transformer", feature_count, 1, 128, 2, 0.1, SEED),
        AdvancedConfig("ft-transformer", feature_count, 1, 192, 3, 0.15, SEED + 1),
    ]


def _fit_advanced(
    name: str,
    kind: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[AdvancedAdapter, dict[str, Any]]:
    adapters: list[AdvancedAdapter] = []
    trials: list[dict[str, Any]] = []
    for config in _advanced_configs(kind, x_fit.shape[1]):
        adapter = fit_advanced_cuda(
            name,
            config,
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
                "config": asdict(config),
                "validation_average_precision": adapter.best_validation_ap,
                "fit_seconds": adapter.fit_seconds,
                "peak_vram_bytes": adapter.peak_vram_bytes,
            }
        )
    index = int(np.argmax([adapter.best_validation_ap for adapter in adapters]))
    selected = adapters[index]
    for other_index, other in enumerate(adapters):
        if other_index != index:
            del other
    torch.cuda.empty_cache()
    return selected, {"trials": trials, "selected": trials[index]}


def _write_failure(paths: Paths, model_name: str, exc: BaseException) -> None:
    failure_dir = paths.repo / "artifacts/v4/failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        failure_dir / f"{model_name}.json",
        {
            "protocol_id": PROTOCOL_ID,
            "model": model_name,
            "status": "FAILED_PRESERVED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "at": utc_now(),
            "cpu_substitution": False,
        },
    )


def develop_and_freeze_b(paths: Paths) -> dict[str, Any]:
    """Run development roles, lock finalists, and write Freeze B without future scoring."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA qualification failed; GPU model development will not use CPU")
    freeze = _load_freeze_a(paths)
    encoder = build_fit_safe_matrix(paths, freeze)
    matrix_path, labels_path, _ = _matrix_paths(paths)
    full = np.load(matrix_path, mmap_mode="r")
    labels = np.load(labels_path)
    role_indices = _role_indices(paths)
    run_root = paths.runs / "v4"
    model_root = paths.models / "v4"
    run_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)
    development: dict[str, Any] = {"protocol_id": PROTOCOL_ID, "models": {}}
    resources: dict[str, Any] = {}

    for model_name, spec in MODEL_SPECS.items():
        contract = str(spec["contract"])
        kind = str(spec["kind"])
        columns = encoder["contract_indices"][contract]
        x_fit = _contract_matrix(full, role_indices["FIT"], columns)
        y_fit = labels[role_indices["FIT"]]
        x_validation = _contract_matrix(full, role_indices["VALIDATION"], columns)
        y_validation = labels[role_indices["VALIDATION"]]
        model: Any = None
        training: dict[str, Any]
        score_fn: Callable[[np.ndarray], np.ndarray]
        try:
            artifact: Path
            peak_vram: int | None = None
            peak_method = "not_applicable"
            if kind == "rules":
                artifact = model_root / f"{model_name}.json"
                write_json(artifact, {"kind": "amount_monotonic_rule", "feature_index": 0})
                score_fn = _rules_score
                training = {
                    "validation_average_precision": float(
                        average_precision_score(y_validation, score_fn(x_validation))
                    ),
                    "fit_seconds": 0.0,
                    "trials": 1,
                }
            elif kind == "logistic":
                model, training = _fit_logistic(x_fit, y_fit, x_validation, y_validation)
                artifact = model_root / f"{model_name}.joblib"
                joblib.dump(model, artifact)

                def score_fn(x: np.ndarray, fitted: Any = model) -> np.ndarray:
                    return cast(np.ndarray, fitted.predict_proba(x)[:, 1])
            elif kind == "xgboost":
                model, training, peak_vram = _fit_xgboost(x_fit, y_fit, x_validation, y_validation)
                peak_method = "nvidia_smi_incremental_sampling"
                artifact = model_root / f"{model_name}.ubj"
                model.save_model(artifact)

                def score_fn(x: np.ndarray, fitted: Any = model) -> np.ndarray:
                    return cast(np.ndarray, fitted.predict(xgb.DMatrix(x)))
            elif kind == "catboost":
                model, training, peak_vram = _fit_catboost(x_fit, y_fit, x_validation, y_validation)
                peak_method = "nvidia_smi_incremental_sampling"
                artifact = model_root / f"{model_name}.cbm"
                model.save_model(artifact)

                def score_fn(x: np.ndarray, fitted: Any = model) -> np.ndarray:
                    return cast(np.ndarray, fitted.predict_proba(x)[:, 1])
            else:
                model, training = _fit_advanced(
                    model_name, kind, x_fit, y_fit, x_validation, y_validation
                )
                artifact = model_root / f"{model_name}.pt"
                model.save(artifact)
                peak_vram = model.peak_vram_bytes
                peak_method = "torch_cuda_max_memory_allocated"
                score_fn = model.score
            score_hashes = _save_development_scores(
                run_root, model_name, score_fn, full, role_indices, columns
            )
            fit_seconds = (
                float(training["fit_seconds"])
                if "fit_seconds" in training
                else float(training["selected"]["fit_seconds"])
            )
            development["models"][model_name] = {
                "status": "PASS",
                "kind": kind,
                "contract": contract,
                "training": training,
                "artifact": str(artifact),
                "artifact_sha256": sha256_file(artifact),
                "development_score_hashes": score_hashes,
            }
            resources[model_name] = asdict(
                ResourceRecord(
                    fit_seconds,
                    peak_vram,
                    peak_method,
                    artifact.stat().st_size,
                )
            )
            del model, score_fn
        except Exception as exc:
            _write_failure(paths, model_name, exc)
            development["models"][model_name] = {
                "status": "FAILED_PRESERVED",
                "kind": kind,
                "contract": contract,
                "failure_artifact": f"artifacts/v4/failures/{model_name}.json",
            }
        finally:
            del x_fit, x_validation
            gc.collect()
            torch.cuda.empty_cache()

    score_dir = run_root / "development_scores"
    policies: dict[str, Any] = {}
    comparison: list[dict[str, Any]] = []
    final_models: list[str] = []
    for model_name, record in development["models"].items():
        if record["status"] != "PASS":
            continue
        calibration_scores = np.load(score_dir / f"{model_name}__CALIBRATION.npy")
        policy_scores = np.load(score_dir / f"{model_name}__POLICY.npy")
        candidate_scores = np.load(score_dir / f"{model_name}__CANDIDATE_SELECTION.npy")
        bundle, candidates = fit_model_policy(
            model_name,
            calibration_scores,
            labels[role_indices["CALIBRATION"]],
            policy_scores,
            labels[role_indices["POLICY"]],
            FRICTION_BUDGETS,
        )
        policy_calibrated = bundle.transform(policy_scores)
        legitimate = labels[role_indices["POLICY"]] == 0
        utilization: dict[str, float] = {}
        frontier: list[dict[str, Any]] = []
        for budget, threshold in sorted(bundle.thresholds.items()):
            allowed = int(np.floor(budget * legitimate.sum()))
            used = int((policy_calibrated[legitimate] >= threshold).sum())
            utilization[str(budget)] = used / allowed if allowed else 1.0
            frontier.append(
                {
                    "budget": budget,
                    **policy_metrics(labels[role_indices["POLICY"]], policy_calibrated, threshold),
                    "budget_allowed_legitimate": allowed,
                    "budget_used_legitimate": used,
                    "budget_utilization": utilization[str(budget)],
                }
            )
        serious = not model_name.startswith("R0_")
        qualified = min(utilization.values()) >= 0.80 or not serious
        policy_path = model_root / f"{model_name}.policy.joblib"
        joblib.dump(bundle, policy_path)
        candidate_calibrated = bundle.transform(candidate_scores)
        candidate_metrics = classification_metrics(
            labels[role_indices["CANDIDATE_SELECTION"]], candidate_calibrated
        ).to_dict()
        policies[model_name] = {
            "calibrator": bundle.calibrator.method,
            "calibrator_candidates": candidates,
            "thresholds": {str(key): value for key, value in bundle.thresholds.items()},
            "policy_frontier": frontier,
            "minimum_budget_utilization": min(utilization.values()),
            "qualified": qualified,
            "policy_artifact": str(policy_path),
            "policy_artifact_sha256": sha256_file(policy_path),
        }
        comparison.append(
            {
                "model": model_name,
                "contract": record["contract"],
                "calibrator": bundle.calibrator.method,
                **candidate_metrics,
                "qualified": qualified,
            }
        )
        if qualified:
            final_models.append(model_name)

    if "B2_XGBOOST_CUDA_IEEE_FULL" not in final_models:
        raise RuntimeError("XGBoost CUDA anchor did not qualify; Freeze B cannot be written")
    write_json(paths.repo / "artifacts/v4/DEVELOPMENT_RESULTS.json", development)
    write_json(paths.repo / "artifacts/v4/POLICY_QUALIFICATION.json", policies)
    write_json(paths.repo / "artifacts/v4/CANDIDATE_SELECTION_RESULTS.json", comparison)
    write_json(paths.repo / "artifacts/v4/MODEL_RESOURCES_DEVELOPMENT.json", resources)
    encoder_path = paths.data / "curated/v4/encoder.json"
    freeze_b = {
        "freeze": "B_FINALIST_LOCKED_READOUT_GATE",
        "protocol_id": PROTOCOL_ID,
        "frozen_at": utc_now(),
        "freeze_a_sha256": sha256_file(paths.repo / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json"),
        "encoder_sha256": sha256_file(encoder_path),
        "matrix_sha256": encoder["matrix_sha256"],
        "selected_hyperparameters": {
            name: development["models"][name]["training"] for name in final_models
        },
        "final_comparison_set": final_models,
        "model_artifacts": {
            name: {
                "path": development["models"][name]["artifact"],
                "sha256": development["models"][name]["artifact_sha256"],
                "contract": development["models"][name]["contract"],
            }
            for name in final_models
        },
        "policy_bundles": {
            name: {
                "path": policies[name]["policy_artifact"],
                "sha256": policies[name]["policy_artifact_sha256"],
                "calibrator": policies[name]["calibrator"],
                "thresholds": policies[name]["thresholds"],
            }
            for name in final_models
        },
        "policy_qualification_sha256": sha256_file(
            paths.repo / "artifacts/v4/POLICY_QUALIFICATION.json"
        ),
        "candidate_selection_sha256": sha256_file(
            paths.repo / "artifacts/v4/CANDIDATE_SELECTION_RESULTS.json"
        ),
        "statistics": freeze["statistics"],
        "tabpfn_protocol": {
            "status": "PENDING_ISOLATED_ENVIRONMENT_INSPECTION",
            "handoff_must_bind": [
                "input_hash",
                "feature_contract_hash",
                "role",
                "checkpoint",
                "package_version",
                "environment_hash",
                "prediction_hash",
            ],
            "limit_override_prohibited": True,
        },
        "locked_readout_authorized": True,
        "locked_predictions_generated_before_freeze": False,
    }
    write_json(paths.repo / "FREEZE_MANIFEST_V4_IEEE_FINAL.json", freeze_b)
    return freeze_b


def _load_model_score_fn(
    name: str, record: dict[str, Any]
) -> tuple[Callable[[np.ndarray], np.ndarray], Any, str]:
    kind = str(MODEL_SPECS[name]["kind"])
    path = Path(record["path"])
    if kind == "rules":
        return _rules_score, None, "numpy_cpu"
    if kind == "logistic":
        model = joblib.load(path)
        return lambda x: model.predict_proba(x)[:, 1], model, "sklearn_cpu"
    if kind == "xgboost":
        model = xgb.Booster()
        model.load_model(path)
        return lambda x: model.predict(xgb.DMatrix(x)), model, "xgboost_dmatrix_correctness"
    if kind == "catboost":
        model = CatBoostClassifier()
        model.load_model(path)
        return (
            lambda x: model.predict_proba(x)[:, 1],
            model,
            "catboost_default_prediction_device_unverified",
        )
    model = AdvancedAdapter.load(path, device="cuda")
    return model.score, model, "torch_cuda"


def _paired_block_statistics(
    transaction_dt: np.ndarray,
    labels: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    candidate_threshold: float,
    baseline_threshold: float,
    replicates: int = 1000,
) -> dict[str, Any]:
    order = np.argsort(transaction_dt, kind="stable")
    blocks = [block for block in np.array_split(order, 24) if len(block)]
    rng = np.random.default_rng(SEED)
    ap_diff: list[float] = []
    capture_diff: list[float] = []
    for _ in range(replicates):
        sampled = rng.integers(0, len(blocks), size=len(blocks))
        indices = np.concatenate([blocks[index] for index in sampled])
        y = labels[indices]
        if len(np.unique(y)) < 2:
            continue
        ap_diff.append(
            float(average_precision_score(y, candidate[indices]))
            - float(average_precision_score(y, baseline[indices]))
        )
        fraud = y == 1
        capture_diff.append(
            float((candidate[indices][fraud] >= candidate_threshold).mean())
            - float((baseline[indices][fraud] >= baseline_threshold).mean())
        )
    return {
        "method": "paired contiguous TransactionDT block bootstrap",
        "block_count": len(blocks),
        "replicates": len(ap_diff),
        "average_precision_difference": {
            "estimate": float(average_precision_score(labels, candidate))
            - float(average_precision_score(labels, baseline)),
            "ci_low": float(np.quantile(ap_diff, 0.025)),
            "ci_high": float(np.quantile(ap_diff, 0.975)),
        },
        "capture_at_1pct_difference": {
            "estimate": float((candidate[labels == 1] >= candidate_threshold).mean())
            - float((baseline[labels == 1] >= baseline_threshold).mean()),
            "ci_low": float(np.quantile(capture_diff, 0.025)),
            "ci_high": float(np.quantile(capture_diff, 0.975)),
        },
    }


def locked_readout(paths: Paths) -> dict[str, Any]:
    """Generate the first LOCKED_FUTURE predictions only after Freeze B exists."""
    freeze_b_path = paths.repo / "FREEZE_MANIFEST_V4_IEEE_FINAL.json"
    if not freeze_b_path.is_file():
        raise RuntimeError("LOCKED_FUTURE readout prohibited until Freeze B exists")
    freeze_b = json.loads(freeze_b_path.read_text())
    if not freeze_b.get("locked_readout_authorized"):
        raise RuntimeError("Freeze B does not authorize locked readout")
    encoder = json.loads((paths.data / "curated/v4/encoder.json").read_text())
    if sha256_file(paths.data / "curated/v4/encoder.json") != freeze_b["encoder_sha256"]:
        raise RuntimeError("frozen encoder hash drift")
    full = np.load(_matrix_paths(paths)[0], mmap_mode="r")
    labels = np.load(_matrix_paths(paths)[1])
    transaction_dt = np.load(_matrix_paths(paths)[2])
    locked_indices = _role_indices(paths)["LOCKED_FUTURE"]
    locked_labels = labels[locked_indices]
    locked_dt = transaction_dt[locked_indices]
    readout_attempt = int(freeze_b.get("readout_attempt", 1))
    prediction_root = paths.runs / f"v4/locked_predictions_r{readout_attempt}"
    prediction_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    calibrated_scores: dict[str, np.ndarray] = {}
    resources = json.loads(
        (paths.repo / "artifacts/v4/MODEL_RESOURCES_DEVELOPMENT.json").read_text()
    )
    for name in freeze_b["final_comparison_set"]:
        model_record = freeze_b["model_artifacts"][name]
        if sha256_file(Path(model_record["path"])) != model_record["sha256"]:
            raise RuntimeError(f"frozen model drift: {name}")
        policy_record = freeze_b["policy_bundles"][name]
        if sha256_file(Path(policy_record["path"])) != policy_record["sha256"]:
            raise RuntimeError(f"frozen policy drift: {name}")
        columns = encoder["contract_indices"][model_record["contract"]]
        matrix = _contract_matrix(full, locked_indices, columns)
        score_fn, model, inference_path = _load_model_score_fn(name, model_record)
        started = time.perf_counter()
        raw_scores = np.asarray(score_fn(matrix), dtype=np.float64)
        if inference_path == "torch_cuda":
            torch.cuda.synchronize() if torch.cuda.is_available() else None
        inference_seconds = time.perf_counter() - started
        if name == "B2_XGBOOST_CUDA_IEEE_FULL":
            inference_path = (
                "xgboost_cuda_booster_dmatrix_transfer_inclusive;"
                "native_cuda_resident_timing_blocked_missing_cupy"
            )
        bundle = cast(ModelPolicyBundle, joblib.load(policy_record["path"]))
        calibrated = bundle.transform(raw_scores)
        calibrated_scores[name] = calibrated
        prediction_path = prediction_root / f"{name}.npz"
        np.savez_compressed(
            prediction_path,
            transaction_id=locked_indices,
            raw_score=raw_scores,
            calibrated_score=calibrated,
        )
        frontier = {
            str(budget): policy_metrics(locked_labels, calibrated, float(bundle.thresholds[budget]))
            for budget in FRICTION_BUDGETS
        }
        slices = []
        for slice_index, indices in enumerate(np.array_split(np.argsort(locked_dt), 8)):
            slices.append(
                {
                    "slice": slice_index,
                    "transaction_dt_min": int(locked_dt[indices].min()),
                    "transaction_dt_max": int(locked_dt[indices].max()),
                    **classification_metrics(locked_labels[indices], calibrated[indices]).to_dict(),
                }
            )
        results[name] = {
            "model": name,
            "contract": model_record["contract"],
            "calibrator": bundle.calibrator.method,
            "metrics": classification_metrics(locked_labels, calibrated).to_dict(),
            "matched_friction": frontier,
            "temporal_slices": slices,
            "prediction_artifact": str(prediction_path),
            "prediction_sha256": sha256_file(prediction_path),
            "prediction_role": "LOCKED_FUTURE",
            "freeze_b_sha256": sha256_file(freeze_b_path),
            "input_matrix_sha256": freeze_b["matrix_sha256"],
        }
        resources[name].update(
            {
                "inference_seconds": inference_seconds,
                "inference_rows": len(matrix),
                "inference_path": inference_path,
                "inference_rows_per_second": len(matrix) / inference_seconds,
            }
        )
        del matrix, raw_scores, calibrated, score_fn, model
        gc.collect()
        torch.cuda.empty_cache()

    baseline_name = "B2_XGBOOST_CUDA_IEEE_FULL"
    baseline = calibrated_scores[baseline_name]
    statistics: dict[str, Any] = {}
    for name, scores in calibrated_scores.items():
        if name == baseline_name:
            continue
        statistics[name] = _paired_block_statistics(
            locked_dt,
            locked_labels,
            scores,
            baseline,
            float(freeze_b["policy_bundles"][name]["thresholds"]["0.01"]),
            float(freeze_b["policy_bundles"][baseline_name]["thresholds"]["0.01"]),
        )
    ordered = sorted(
        results,
        key=lambda name: results[name]["metrics"]["average_precision"],
        reverse=True,
    )
    best = ordered[0]
    if best == baseline_name:
        external_decision = "CONFIRM_XGBOOST"
    else:
        mapping = {
            "B3_CATBOOST_GPU_IEEE_FULL": "FAVOR_CATBOOST",
            "M6_TABM_IEEE_EDGE": "FAVOR_TABM",
            "M7_TABM_MINI_IEEE_EDGE": "FAVOR_TABM_MINI",
            "M8_FT_TRANSFORMER_IEEE_EDGE": "FAVOR_FT_TRANSFORMER",
        }
        comparison = statistics.get(best, {}).get("average_precision_difference", {})
        external_decision = (
            mapping.get(best, "INCONCLUSIVE_EXTERNAL")
            if comparison.get("ci_low", 0) > 0
            else "INCONCLUSIVE_EXTERNAL"
        )
    edge_models = [name for name in ordered if results[name]["contract"] != "IEEE_FULL"]
    locked = {
        "protocol_id": freeze_b["protocol_id"],
        "read_at": utc_now(),
        "freeze_b_sha256": sha256_file(freeze_b_path),
        "role": "LOCKED_FUTURE",
        "rows": len(locked_indices),
        "results": results,
        "paired_block_statistics": statistics,
        "ranking_by_average_precision": ordered,
        "best_external_model": best,
        "best_edge_model": edge_models[0],
        "external_decision": external_decision,
        "superiority_requires_interval": True,
    }
    write_json(paths.repo / "artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json", locked)
    write_json(paths.repo / "artifacts/v4/MODEL_RESOURCE_EVIDENCE.json", resources)
    return locked


def preserve_attempt1_and_amend_r2(paths: Paths) -> dict[str, Any]:
    """Preserve the failed first readout and make a systems-only successor freeze."""
    attempt_dir = paths.repo / "artifacts/v4/attempt1"
    if attempt_dir.exists():
        raise RuntimeError("attempt1 is already preserved; refusing to overwrite it")
    attempt_dir.mkdir(parents=True)
    freeze_a_path = paths.repo / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json"
    freeze_b_path = paths.repo / "FREEZE_MANIFEST_V4_IEEE_FINAL.json"
    shutil.copy2(freeze_a_path, attempt_dir / freeze_a_path.name)
    shutil.copy2(freeze_b_path, attempt_dir / freeze_b_path.name)
    partial_source = paths.runs / "v4/locked_predictions"
    partial_target = paths.runs / "v4/locked_predictions_attempt1_failed"
    if partial_target.exists():
        raise RuntimeError("attempt1 runtime target already exists")
    if partial_source.exists():
        shutil.move(str(partial_source), partial_target)
    partial_files = {
        path.name: {
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(partial_target.glob("*"))
        if path.is_file()
    }
    failure = {
        "protocol_id": PROTOCOL_ID,
        "attempt": 1,
        "status": "PRESERVED_PROTOCOL_DEFECT",
        "failed_at": utc_now(),
        "defect": (
            "XGBoost torch CUDA in-place prediction requires CuPy in XGBoost 3.2.0; "
            "CuPy is absent from the immutable DeviceGuard scientific environment"
        ),
        "scientific_dmatrix_prediction_completed_in_memory": True,
        "xgboost_result_persisted": False,
        "partial_predictions": partial_files,
        "locked_metrics_published": False,
        "rescue_prohibited": True,
        "successor_protocol": f"{PROTOCOL_ID}-r2",
    }
    write_json(attempt_dir / "LOCKED_READOUT_FAILURE.json", failure)

    freeze_a = json.loads(freeze_a_path.read_text())
    freeze_a["protocol_id"] = f"{PROTOCOL_ID}-r2"
    freeze_a["frozen_at"] = utc_now()
    freeze_a["successor_of"] = PROTOCOL_ID
    freeze_a["amendment_scope"] = "systems timing path only; all scientific choices unchanged"
    freeze_a["xgboost_systems_timing"] = (
        "DMatrix transfer-inclusive timing is reported as qualified, non-native timing; "
        "native CUDA-resident throughput remains BLOCKED_MISSING_CUPY"
    )
    freeze_a["attempt1_preserved_at"] = "artifacts/v4/attempt1"
    write_json(freeze_a_path, freeze_a)

    freeze_b = json.loads(freeze_b_path.read_text())
    freeze_b["protocol_id"] = f"{PROTOCOL_ID}-r2"
    freeze_b["frozen_at"] = utc_now()
    freeze_b["freeze_a_sha256"] = sha256_file(freeze_a_path)
    freeze_b["readout_attempt"] = 2
    freeze_b["successor_of"] = PROTOCOL_ID
    freeze_b["amendment_scope"] = "systems timing path only; frozen scientific bundles unchanged"
    freeze_b["xgboost_systems_timing"] = {
        "scientific_correctness": "Booster.predict with explicit DMatrix",
        "throughput": "transfer-inclusive DMatrix timing; not native CUDA-resident inference",
        "native_cuda_resident": "BLOCKED_MISSING_CUPY_ENVIRONMENT_PRESERVATION",
    }
    freeze_b["attempt1_failure_sha256"] = sha256_file(attempt_dir / "LOCKED_READOUT_FAILURE.json")
    write_json(freeze_b_path, freeze_b)
    return freeze_b


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--develop-and-freeze-b", action="store_true")
    group.add_argument("--locked-readout", action="store_true")
    group.add_argument("--preserve-attempt1-amend-r2", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("DEVICEGUARD_REPO", str(Path.cwd()))
    paths = Paths.from_environment()
    if args.preserve_attempt1_amend_r2:
        result = preserve_attempt1_and_amend_r2(paths)
        print(json.dumps({"protocol": result["protocol_id"], "readout_attempt": 2}))
    elif args.develop_and_freeze_b:
        result = develop_and_freeze_b(paths)
        print(json.dumps({"freeze": result["freeze"], "models": result["final_comparison_set"]}))
    else:
        result = locked_readout(paths)
        print(
            json.dumps(
                {
                    "decision": result["external_decision"],
                    "best": result["best_external_model"],
                }
            )
        )


if __name__ == "__main__":
    main()
