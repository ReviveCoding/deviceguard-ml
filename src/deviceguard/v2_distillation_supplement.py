"""Pre-frozen same-seed teacher/student distillation supplement for v2."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import Paths
from .features import (
    EDGE_FEATURES,
    FULL_FEATURES,
    assign_temporal_roles,
    build_features,
    model_matrix,
)
from .governance import sha256_file, utc_now, write_json
from .simulator import SimulationConfig, generate_stream
from .v2_models import AdvancedAdapter, AdvancedConfig, fit_advanced_cuda
from .v2_pipeline import BUDGETS, _policy_bootstrap
from .v2_policy import evaluate_model_policy, fit_model_policy

SUPPLEMENT_ID = "deviceguard-v2-distillation-paired-20260907"
MODEL_SEED = 20261158
LOCKED_SEED = 95901


def _policy_utilization(
    bundle: Any, scores: np.ndarray, labels: np.ndarray
) -> list[dict[str, Any]]:
    calibrated = bundle.transform(scores)
    legitimate = labels == 0
    legitimate_count = int(legitimate.sum())
    rows: list[dict[str, Any]] = []
    for budget, threshold in bundle.thresholds.items():
        allowed = int(np.floor(budget * legitimate_count))
        used = int((calibrated[legitimate] >= threshold).sum())
        utilization = used / allowed if allowed else 1.0
        if utilization < 0.80:
            raise RuntimeError(f"Distillation supplement policy underfill at {budget}")
        rows.append(
            {
                "target_friction": budget,
                "allowed_legitimate": allowed,
                "used_legitimate": used,
                "utilization": utilization,
            }
        )
    return rows


def run(paths: Paths) -> None:
    development_path = paths.data / "curated/v2/open_core_v2_development_features.parquet"
    development = pd.read_parquet(development_path)
    roles = assign_temporal_roles(development, "2026-01-01", 100)
    fit_mask = roles.eq("FIT").to_numpy()
    validation_mask = roles.eq("VALIDATION").to_numpy()
    calibration_mask = roles.eq("CALIBRATION").to_numpy()
    policy_mask = roles.eq("POLICY").to_numpy()
    y = development["is_fraud"].to_numpy(dtype=np.int8)
    x_edge = model_matrix(development, EDGE_FEATURES)
    x_full = model_matrix(development, FULL_FEATURES)
    teacher_path = paths.models / "v2/tabm_full_teacher.pt"
    teacher = AdvancedAdapter.load(teacher_path, device="cuda")
    soft_targets = teacher.score(x_full[fit_mask])
    config = AdvancedConfig(
        "tabm-mini",
        x_edge.shape[1],
        ensemble_members=16,
        d_block=128,
        n_blocks=2,
        dropout=0.1,
        seed=MODEL_SEED,
    )
    models: dict[str, AdvancedAdapter] = {}
    models["plain_same_seed"] = fit_advanced_cuda(
        "plain_same_seed",
        config,
        x_edge[fit_mask],
        y[fit_mask],
        x_edge[validation_mask],
        y[validation_mask],
        epochs=14,
        patience=4,
    )
    models["distilled_same_seed"] = fit_advanced_cuda(
        "distilled_same_seed",
        config,
        x_edge[fit_mask],
        y[fit_mask],
        x_edge[validation_mask],
        y[validation_mask],
        epochs=14,
        patience=4,
        soft_targets=soft_targets,
        distillation_alpha=0.5,
        temperature=2.0,
    )
    model_hashes: dict[str, str] = {}
    bundles: dict[str, Any] = {}
    calibration_selection: list[dict[str, Any]] = []
    policy_audit: list[dict[str, Any]] = []
    for name, model in models.items():
        path = paths.models / f"v2/{name}.pt"
        model.save(path)
        model_hashes[name] = sha256_file(path)
        raw = model.score(x_edge)
        bundle, rows = fit_model_policy(
            name,
            raw[calibration_mask],
            y[calibration_mask],
            raw[policy_mask],
            y[policy_mask],
            BUDGETS,
        )
        bundles[name] = bundle
        calibration_selection.extend(rows)
        policy_audit.extend(
            {"model": name, **row}
            for row in _policy_utilization(bundle, raw[policy_mask], y[policy_mask])
        )
    policy_path = paths.models / "v2/distillation_same_seed_policies.joblib"
    joblib.dump(bundles, policy_path)
    freeze = {
        "protocol_id": SUPPLEMENT_ID,
        "frozen_at": utc_now(),
        "scope": "paired distillation supplement; cannot alter main v2 decision",
        "development_sha256": sha256_file(development_path),
        "teacher_sha256": sha256_file(teacher_path),
        "model_configuration": asdict(config),
        "only_intended_treatment_difference": "distillation loss enabled",
        "distillation_alpha": 0.5,
        "temperature": 2.0,
        "model_hashes": model_hashes,
        "policy_bundle_sha256": sha256_file(policy_path),
        "calibrators": {name: bundle.calibrator.method for name, bundle in bundles.items()},
        "thresholds": {
            name: {str(key): value for key, value in bundle.thresholds.items()}
            for name, bundle in bundles.items()
        },
        "policy_budget_audit": policy_audit,
        "locked_generator_configuration": {
            "seed": LOCKED_SEED,
            "start_date": "2026-10-01",
            "days": 65,
            "include_novel": True,
            "protocol": "v2_distillation_paired_locked",
        },
    }
    freeze_path = paths.repo / "artifacts/v2/FREEZE_DISTILLATION_PAIRED.json"
    write_json(freeze_path, freeze)

    raw_locked, metadata = generate_stream(
        SimulationConfig(
            seed=LOCKED_SEED,
            start_date="2026-10-01",
            days=65,
            include_novel=True,
            protocol="v2_distillation_paired_locked",
        )
    )
    locked = build_features(raw_locked)
    locked_path = paths.data / "curated/v2/distillation_paired_locked_features.parquet"
    locked.to_parquet(locked_path, index=False, compression="zstd")
    x_locked = model_matrix(locked, EDGE_FEATURES)
    y_locked = locked["is_fraud"].to_numpy(dtype=np.int8)
    family = locked["fraud_family"].astype(str).to_numpy()
    metrics: list[dict[str, Any]] = []
    frontier: list[dict[str, Any]] = []
    predictions = locked.loc[:, ["transaction_id", "t_event", "is_fraud", "fraud_family"]].copy()
    for name, model in models.items():
        raw = model.score(x_locked)
        calibrated = bundles[name].transform(raw)
        summary, rows = evaluate_model_policy(bundles[name], raw, y_locked, family)
        metrics.append(summary)
        frontier.extend(rows)
        predictions[f"{name}_score"] = calibrated
    primary = {str(row["model"]): row for row in frontier if float(row["target_friction"]) == 0.01}
    difference = _policy_bootstrap(
        locked,
        predictions["distilled_same_seed_score"].to_numpy(),
        float(primary["distilled_same_seed"]["threshold"]),
        predictions["plain_same_seed_score"].to_numpy(),
        float(primary["plain_same_seed"]["threshold"]),
    )
    canonical = paths.runtime / "evidence/canonical/v2"
    pd.DataFrame(metrics).to_parquet(canonical / "distillation_paired_metrics.parquet", index=False)
    pd.DataFrame(frontier).to_parquet(
        canonical / "distillation_paired_frontier.parquet", index=False
    )
    predictions.to_parquet(canonical / "distillation_paired_predictions.parquet", index=False)
    pd.DataFrame(calibration_selection).to_parquet(
        canonical / "distillation_paired_calibrators.parquet", index=False
    )
    result = {
        "protocol_id": SUPPLEMENT_ID,
        "completed_at": utc_now(),
        "freeze_sha256": sha256_file(freeze_path),
        "locked_data_sha256": sha256_file(locked_path),
        "locked_metadata": metadata,
        "metrics": metrics,
        "primary_frontier": list(primary.values()),
        "paired_day_block_difference": difference,
        "interpretation": (
            "DISTILLATION_IMPROVED_AP"
            if float(difference["ap_ci_low"]) > 0
            else "DISTILLATION_SUPERIORITY_NOT_ESTABLISHED"
        ),
    }
    write_json(paths.repo / "artifacts/v2/distillation_paired_result.json", result)
    print(json.dumps(result, indent=2))


def main() -> None:
    run(Paths.from_environment())


if __name__ == "__main__":
    main()
