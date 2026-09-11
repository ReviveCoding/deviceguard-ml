"""Isolated official TabPFN-3 qualification and inference for DeviceGuard v5."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tabpfn import TabPFNClassifier
from tabpfn.browser_auth import (
    _get_license_name,
    check_license_accepted,
    get_cached_token,
    verify_token,
)
from tabpfn.constants import ModelVersion
from tabpfn.model_loading import ModelSource
from tabpfn.settings import settings

from .config import Paths
from .governance import sha256_file, sha256_json, utc_now, write_json

PROTOCOL_ID = "deviceguard-v5-edge-controlled-external-20260907-r2"
SEED = 20260907
CHECKPOINT_ROOT = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime/models/tabpfn-v5")
CHECKPOINT_NAME = "tabpfn-v3-classifier-v3_default.ckpt"
CHECKPOINT_PATH = CHECKPOINT_ROOT / CHECKPOINT_NAME
TABPFN_ENV = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/tabpfn-v4")
EXPECTED_CHECKPOINT_SHA256 = "d0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988"


def _configure() -> None:
    os.environ["TABPFN_NO_BROWSER"] = "1"
    os.environ["TABPFN_MODEL_CACHE_DIR"] = str(CHECKPOINT_ROOT)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def _classifier() -> TabPFNClassifier:
    """Return the frozen official default-checkpoint inference configuration."""
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V3,
        model_path=CHECKPOINT_PATH,
        device="cuda",
        ignore_pretraining_limits=False,
        n_estimators=8,
        fit_mode="fit_with_cache",
        memory_saving_mode="auto",
        keep_cache_on_device=True,
        random_state=SEED,
        inference_precision="auto",
        show_progress_bar=False,
    )


def qualify(paths: Paths) -> dict[str, Any]:
    """Verify authorization, checkpoint identity, documented limits, and CUDA."""
    _configure()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("TabPFN-3 qualification requires exactly one visible CUDA GPU")
    token = get_cached_token()
    license_name = _get_license_name("tabpfn_3")
    token_valid = verify_token(token, settings.tabpfn.auth_api_url) if token else False
    accepted = (
        check_license_accepted(token, settings.tabpfn.auth_api_url, license_name)
        if token and token_valid is True
        else False
    )
    if token_valid is not True or accepted is not True:
        raise RuntimeError("BLOCKED_USER_ACTION: official TabPFN-3 authorization gate failed")
    if not CHECKPOINT_PATH.is_file():
        raise RuntimeError("authorized official TabPFN-3 checkpoint is absent")
    checkpoint_hash = sha256_file(CHECKPOINT_PATH)
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("TabPFN-3 checkpoint hash drift")
    model = _classifier()
    config = model.get_inference_config()
    props = torch.cuda.get_device_properties(0)
    package_inventory = sorted(
        (distribution.metadata["Name"], distribution.version)
        for distribution in importlib.metadata.distributions()
        if distribution.metadata["Name"]
    )
    result: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "qualified_at": utc_now(),
        "status": "AUTHORIZED_QUALIFIED",
        "authorization": {
            "credential_present": token is not None,
            "token_api_valid": token_valid,
            "weight_license_accepted": accepted,
            "credential_value_recorded": False,
        },
        "package": {
            "name": "tabpfn",
            "version": importlib.metadata.version("tabpfn"),
            "environment": str(TABPFN_ENV),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "environment_package_inventory": package_inventory,
            "environment_package_inventory_sha256": sha256_json(package_inventory),
        },
        "checkpoint": {
            "repository": ModelSource.get_classifier_v3().repo_id,
            "model_version": "v3",
            "architecture": type(model.model_).__name__,
            "filename": CHECKPOINT_NAME,
            "path": str(CHECKPOINT_PATH),
            "sha256": checkpoint_hash,
            "size_bytes": CHECKPOINT_PATH.stat().st_size,
        },
        "documented_limits": {
            "maximum_samples": config.MAX_NUMBER_OF_SAMPLES,
            "maximum_features": config.MAX_NUMBER_OF_FEATURES,
            "maximum_classes": config.MAX_NUMBER_OF_CLASSES,
            "source": "checkpoint-embedded official InferenceConfig",
            "ignore_pretraining_limits": False,
        },
        "gpu": {
            "model": props.name,
            "total_memory_bytes": props.total_memory,
            "physical_visible_count": torch.cuda.device_count(),
            "bf16_supported": torch.cuda.is_bf16_supported(),
        },
        "licenses": {
            "weight_license": license_name,
            "weight_license_boundary": "NON_COMMERCIAL_FOUNDATION_MODEL_BENCHMARK",
            "code_license": ("Prior Labs License v1.2 (Apache 2.0 with Additional Provision)"),
            "commercial_deployability": False,
        },
        "credential_fields_serialized": [],
    }
    write_json(paths.repo / "artifacts/v5/TABPFN3_QUALIFICATION.json", result)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _load_inputs(paths: Paths) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    edge = np.load(paths.data / "curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    # Keep labels lazy so development inference reads FIT outcomes only.
    labels = np.load(paths.data / "curated/v5/labels.npy", mmap_mode="r")
    role_file = np.load(paths.data / "validated/v5/role_indices.npz")
    roles = {name: role_file[name] for name in role_file.files}
    return edge, labels, roles


def _validate_qualification(paths: Paths) -> dict[str, Any]:
    qualification_path = paths.repo / "artifacts/v5/TABPFN3_QUALIFICATION.json"
    qualification = json.loads(qualification_path.read_text())
    if qualification["authorization"]["token_api_valid"] is not True:
        raise RuntimeError("TabPFN token is not qualified")
    if qualification["authorization"]["weight_license_accepted"] is not True:
        raise RuntimeError("TabPFN weight license is not accepted")
    if sha256_file(CHECKPOINT_PATH) != qualification["checkpoint"]["sha256"]:
        raise RuntimeError("TabPFN checkpoint drift")
    return qualification


def _fit_and_score(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_score: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    _configure()
    if not torch.cuda.is_available():
        raise RuntimeError("TabPFN-3 GPU path failed; CPU substitution is prohibited")
    model = _classifier()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.fit(x_fit, y_fit)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    scores = np.asarray(model.predict_proba(x_score)[:, 1], dtype=np.float64)
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - started
    resource = {
        "fit_seconds": fit_seconds,
        "inference_seconds": inference_seconds,
        "inference_rows": len(x_score),
        "inference_rows_per_second": len(x_score) / inference_seconds,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_vram_method": "torch_cuda_max_memory_allocated",
        "inference_path": "official_tabpfn3_cuda_fit_with_cache",
        "n_estimators": 8,
        "fit_mode": "fit_with_cache",
        "inference_precision": "auto_cuda_autocast",
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return scores, resource


def develop(paths: Paths) -> dict[str, Any]:
    """Fit only on FIT and persist unlabeled development-role raw scores."""
    qualification = _validate_qualification(paths)
    freeze_a_path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json"
    freeze_a = json.loads(freeze_a_path.read_text())
    if freeze_a["tabpfn"]["training_sample_rule"] != "ALL_FIT_ROWS_CHRONOLOGICAL":
        raise RuntimeError("unexpected TabPFN sample rule")
    edge, labels, roles = _load_inputs(paths)
    fit_index = roles["FIT"]
    if len(fit_index) > qualification["documented_limits"]["maximum_samples"]:
        raise RuntimeError("complete FIT role exceeds the official TabPFN-3 limit")
    score_roles = ("CALIBRATION", "POLICY", "CANDIDATE_SELECTION")
    combined_index = np.concatenate([roles[name] for name in score_roles])
    scores, resource = _fit_and_score(
        np.ascontiguousarray(edge[fit_index]),
        labels[fit_index],
        np.ascontiguousarray(edge[combined_index]),
    )
    score_root = paths.runs / "v5/development_scores"
    score_root.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    offset = 0
    for name in score_roles:
        count = len(roles[name])
        path = score_root / f"tabpfn3_edge__{name}.npy"
        np.save(path, scores[offset : offset + count])
        hashes[name] = sha256_file(path)
        offset += count
    spec = {
        "protocol_id": PROTOCOL_ID,
        "model": "tabpfn3_edge",
        "checkpoint_sha256": qualification["checkpoint"]["sha256"],
        "training_rows": len(fit_index),
        "training_index_sha256": sha256_json(fit_index.tolist()),
        "feature_count": edge.shape[1],
        "feature_contract": "IEEE_EDGE",
        "configuration": {
            "n_estimators": 8,
            "fit_mode": "fit_with_cache",
            "memory_saving_mode": "auto",
            "keep_cache_on_device": True,
            "random_state": SEED,
            "inference_precision": "auto",
            "ignore_pretraining_limits": False,
        },
        "development_score_hashes": hashes,
        "resource": resource,
    }
    spec_path = paths.models / "v5/tabpfn3_edge_spec.json"
    write_json(spec_path, spec)
    result = {**spec, "artifact": str(spec_path), "artifact_sha256": sha256_file(spec_path)}
    write_json(paths.repo / "artifacts/v5/TABPFN3_DEVELOPMENT.json", result)
    return result


def locked_predict(paths: Paths) -> dict[str, Any]:
    """Create raw LOCKED_FUTURE_V5 scores only after Freeze B authorization."""
    qualification = _validate_qualification(paths)
    freeze_b_path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json"
    freeze_b = json.loads(freeze_b_path.read_text())
    if not freeze_b.get("locked_readout_authorized"):
        raise RuntimeError("Freeze B does not authorize TabPFN locked prediction")
    record = freeze_b["model_artifacts"]["tabpfn3_edge"]
    if record["checkpoint_sha256"] != qualification["checkpoint"]["sha256"]:
        raise RuntimeError("Freeze B checkpoint binding mismatch")
    if sha256_file(Path(record["path"])) != record["sha256"]:
        raise RuntimeError("TabPFN model specification drift")
    edge, labels, roles = _load_inputs(paths)
    scores, resource = _fit_and_score(
        np.ascontiguousarray(edge[roles["FIT"]]),
        labels[roles["FIT"]],
        np.ascontiguousarray(edge[roles["LOCKED_FUTURE_V5"]]),
    )
    prediction_path = paths.runs / "v5/locked_raw/tabpfn3_edge.npy"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(prediction_path, scores)
    result = {
        "protocol_id": PROTOCOL_ID,
        "model": "tabpfn3_edge",
        "role": "LOCKED_FUTURE_V5",
        "raw_prediction_path": str(prediction_path),
        "raw_prediction_sha256": sha256_file(prediction_path),
        "freeze_b_sha256": sha256_file(freeze_b_path),
        "resource": resource,
        "metrics_computed": False,
    }
    write_json(paths.repo / "artifacts/v5/TABPFN3_LOCKED_PREDICTION.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--qualify", action="store_true")
    group.add_argument("--develop", action="store_true")
    group.add_argument("--locked-predict", action="store_true")
    args = parser.parse_args()
    paths = Paths.from_environment()
    if args.qualify:
        result = qualify(paths)
    elif args.develop:
        result = develop(paths)
    else:
        result = locked_predict(paths)
    print(json.dumps({"status": result.get("status", "PASS"), "protocol_id": PROTOCOL_ID}))


if __name__ == "__main__":
    main()
