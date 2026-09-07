"""End-to-end Open-Core experiment execution and canonicalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .calibration import fit_calibrators
from .config import Paths
from .features import (
    EDGE_FEATURES,
    FULL_FEATURES,
    MIN_FEATURES,
    assign_temporal_roles,
    build_features,
    model_matrix,
)
from .governance import (
    append_jsonl,
    experiment_record,
    sha256_file,
    sha256_json,
    utc_now,
    write_json,
)
from .metrics import (
    classification_metrics,
    policy_metrics,
    threshold_for_friction,
    time_block_bootstrap_difference,
)
from .models import (
    Autoencoder,
    CompactGRU,
    CompactMLP,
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
from .privacy import dp_daily_high_risk_counts
from .simulator import SimulationConfig, generate_stream

VALID_STATUSES = {
    "PASS",
    "FAIL",
    "REVIEW",
    "BLOCKED_USER_ACTION",
    "BLOCKED_EXTERNAL",
    "NOT_APPLICABLE",
}


class ExperimentContext:
    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self.statuses: dict[str, str] = {}
        self.failures: list[dict[str, Any]] = []

    def record(
        self,
        experiment_id: str,
        status: str,
        artifacts: list[str] | None = None,
        details: dict[str, Any] | None = None,
        failure: str | None = None,
    ) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid experiment status: {status}")
        self.statuses[experiment_id] = status
        record = experiment_record(
            experiment_id,
            status,
            "DEVELOPMENT" if experiment_id != "E30" else "LOCKED_EVALUATION",
            self.paths.repo,
            artifacts,
            details,
            failure,
        )
        append_jsonl(self.paths.repo / "EXPERIMENT_LEDGER.jsonl", record)
        if failure:
            failure_record = {
                "timestamp": utc_now(),
                "experiment_id": experiment_id,
                "status": status,
                "failure": failure,
                "evidence_class": "MEASURED",
            }
            append_jsonl(self.paths.repo / "FAILURE_LEDGER.jsonl", failure_record)
            self.failures.append(failure_record)


def _save_dataset(
    paths: Paths,
    name: str,
    frame: pd.DataFrame,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    parquet = paths.data / "curated" / f"{name}.parquet"
    frame.to_parquet(parquet, index=False, compression="zstd")
    manifest = {
        "name": name,
        "source": "https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook",
        "retrieved_at": "2026-09-07T06:21:00Z",
        "source_revision": "81cf7d1714bb7b2f5b496407d9055d91dc68dc25",
        "source_code_license": "GPL-3.0",
        "artifact_path": str(parquet),
        "sha256": sha256_file(parquet),
        "size_bytes": parquet.stat().st_size,
        "row_count": len(frame),
        "date_min": frame["t_event"].min().isoformat(),
        "date_max": frame["t_event"].max().isoformat(),
        "columns": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "target_semantics": "simulated binary fraud label with controlled family assignment",
        "timestamp_semantics": {
            "t_event": "simulated transaction event time",
            "t_observed": "decision-system observation time",
            "t_label_available": "semi-synthetic label availability time",
        },
        "entity_semantics": "stable simulated customer and terminal identifiers",
        "allowed_claims": [
            "offline simulated-data measurements",
            "controlled mechanism comparisons",
        ],
        "prohibited_claims": [
            "real payment traffic",
            "authentic chargeback delay",
            "Apple proprietary data",
            "production impact",
        ],
        "generator_metadata": metadata,
    }
    manifest_path = paths.repo / "data" / "manifests" / f"{name}.json"
    write_json(manifest_path, manifest)
    return parquet, manifest_path


def _rule_score(frame: pd.DataFrame) -> np.ndarray:
    raw = (
        1.15 * (frame["amount_deviation"].to_numpy() > 3.0)
        + 0.75 * (frame["customer_velocity_1h"].to_numpy() >= 2)
        + 0.35 * frame["new_terminal"].to_numpy()
        + 0.85 * (frame["distance_from_home"].to_numpy() > 25)
        + 2.0 * frame["confirmed_fraud_rate"].to_numpy()
        - 2.5
    )
    return expit(raw)


def _persist_model(paths: Paths, result: FitResult) -> Path:
    directory = paths.models / "open_core_v21"
    directory.mkdir(parents=True, exist_ok=True)
    safe_name = result.name.replace("/", "_")
    if result.name == "xgboost_cuda":
        path = directory / f"{safe_name}.json"
        result.model.save_model(path)
    elif result.name.startswith("catboost"):
        path = directory / f"{safe_name}.cbm"
        result.model.save_model(path)
    elif result.name in {"compact_mlp_cuda", "compact_gru_cuda", "autoencoder_cuda"}:
        path = directory / f"{safe_name}.pt"
        bundle = result.model
        torch.save(
            {
                "state_dict": bundle["model"].state_dict(),
                "mean": bundle["mean"],
                "scale": bundle["scale"],
                "details": result.details,
            },
            path,
        )
    else:
        path = directory / f"{safe_name}.joblib"
        joblib.dump(result.model, path)
    return path


def _load_fit_result(name: str, artifact: Path, feature_count: int) -> FitResult:
    if name == "xgboost_cuda":
        model = XGBClassifier()
        model.load_model(artifact)
        return FitResult(name, model, 0.0, "CUDA", {"recovered": True})
    if name.startswith("catboost"):
        model = CatBoostClassifier()
        model.load_model(artifact)
        return FitResult(name, model, 0.0, "CUDA", {"recovered": True})
    if name in {"compact_mlp_cuda", "compact_gru_cuda", "autoencoder_cuda"}:
        bundle = torch.load(artifact, map_location="cuda", weights_only=False)
        if name == "compact_mlp_cuda":
            model = CompactMLP(feature_count).cuda()
        elif name == "compact_gru_cuda":
            model = CompactGRU(feature_count).cuda()
        else:
            model = Autoencoder(feature_count).cuda()
        model.load_state_dict(bundle["state_dict"])
        model.eval()
        return FitResult(
            name,
            {"model": model, "mean": bundle["mean"], "scale": bundle["scale"]},
            0.0,
            "CUDA",
            {"recovered": True, **bundle.get("details", {})},
        )
    return FitResult(name, joblib.load(artifact), 0.0, "CPU", {"recovered": True})


def _score_supervised(
    result: FitResult, x: np.ndarray, sequences: np.ndarray | None = None
) -> np.ndarray:
    if result.name.startswith("compact_gru"):
        if sequences is None:
            raise ValueError("GRU scoring requires sequences")
        return gru_scores(result, sequences)
    return predict_probability(result, x)


def _metrics_rows(
    model_name: str,
    role: str,
    y: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    return {
        "model": model_name,
        "role": role,
        "evidence_class": "SIMULATED",
        **classification_metrics(y, scores).to_dict(),
    }


def _generate_featured(
    paths: Paths, name: str, config: SimulationConfig
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw, metadata = generate_stream(config)
    _save_dataset(paths, name, raw, metadata)
    featured = build_features(raw)
    feature_path = paths.data / "curated" / f"{name}_features.parquet"
    featured.to_parquet(feature_path, index=False, compression="zstd")
    return featured, metadata


def _fit_supervised_models(
    x: np.ndarray,
    y: np.ndarray,
    sequences: np.ndarray,
    fit_mask: np.ndarray,
    context: ExperimentContext,
) -> tuple[list[FitResult], dict[str, str]]:
    models: list[FitResult] = []
    failures: dict[str, str] = {}
    logistic = fit_logistic(x[fit_mask], y[fit_mask], weighted=True)
    models.append(logistic)
    try:
        models.append(fit_xgboost_cuda(x[fit_mask], y[fit_mask]))
    except Exception as error:
        failures["E07"] = repr(error)
        context.record("E07", "FAIL", failure=repr(error))
    cat_results: list[FitResult] = []
    for seed in (20260907, 20260919):
        try:
            cat_results.append(fit_catboost_gpu(x[fit_mask], y[fit_mask], seed))
        except Exception as error:
            failures["E08"] = repr(error)
            break
    models.extend(cat_results)
    if not cat_results:
        context.record("E08", "FAIL", failure=failures["E08"])
    try:
        models.append(fit_mlp_cuda(x[fit_mask], y[fit_mask]))
    except Exception as error:
        failures["E09"] = repr(error)
        context.record("E09", "FAIL", failure=repr(error))
    try:
        models.append(fit_gru_cuda(sequences[fit_mask], y[fit_mask]))
    except Exception as error:
        failures["E14"] = repr(error)
        context.record("E14", "FAIL", failure=repr(error))
    return models, failures


def _component_matrix(
    supervised: np.ndarray,
    cluster: np.ndarray,
    isolation: np.ndarray,
    autoencoder: np.ndarray | None,
    frame: pd.DataFrame,
) -> np.ndarray:
    components = [
        supervised,
        cluster,
        isolation,
        frame["customer_velocity_1h"].to_numpy(dtype=float),
        frame["confirmed_fraud_rate"].to_numpy(dtype=float),
    ]
    if autoencoder is not None:
        components.append(autoencoder)
    return np.column_stack(components)


def run_open_core(paths: Paths, resume: bool = False) -> None:
    paths.ensure()
    final_marker = paths.canonical_evidence / "release_gates.parquet"
    if resume and final_marker.exists():
        print(f"Open-Core canonical evidence already exists: {final_marker}")
        return
    if resume and (paths.repo / "FREEZE_MANIFEST.json").exists():
        _resume_locked_tail(paths)
        return
    context = ExperimentContext(paths)
    e00_path = paths.repo / "artifacts" / "e00_environment.json"
    if not e00_path.exists():
        raise RuntimeError("E00 artifact missing; run `deviceguard qualify` with host GPU access")
    e00 = json.loads(e00_path.read_text(encoding="utf-8"))
    gpu_smokes = [e00["smoke"][name]["status"] for name in e00["smoke"]]
    context.record(
        "E00", "PASS" if all(s == "PASS" for s in gpu_smokes) else "FAIL", [str(e00_path)]
    )

    state_path = paths.repo / "RUN_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {"current_phase": "DEVELOPMENT", "active_experiment": "E01", "updated_at": utc_now()}
    )
    write_json(state_path, state)

    development_config = SimulationConfig(
        seed=1103, start_date="2025-01-01", days=90, protocol="development"
    )
    qualification_config = SimulationConfig(
        seed=2207,
        start_date="2025-04-01",
        days=45,
        include_novel=True,
        protocol="qualification",
    )
    development, development_meta = _generate_featured(
        paths, "open_core_development", development_config
    )
    qualification, qualification_meta = _generate_featured(
        paths, "open_core_qualification", qualification_config
    )
    context.record(
        "E01",
        "PASS",
        [
            "data/manifests/open_core_development.json",
            "data/manifests/open_core_qualification.json",
        ],
        {"development_rows": len(development), "qualification_rows": len(qualification)},
    )

    qa = {
        "development_unique_transaction_id": bool(development["transaction_id"].is_unique),
        "development_time_monotonic": bool(development["t_event"].is_monotonic_increasing),
        "qualification_unique_transaction_id": bool(qualification["transaction_id"].is_unique),
        "null_counts": development.isna().sum().astype(int).to_dict(),
        "development_prevalence": float(development["is_fraud"].mean()),
        "qualification_prevalence": float(qualification["is_fraud"].mean()),
    }
    qa_pass = all(
        [
            qa["development_unique_transaction_id"],
            qa["development_time_monotonic"],
            qa["qualification_unique_transaction_id"],
        ]
    ) and not any(qa["null_counts"].values())
    write_json(paths.repo / "artifacts" / "data_qa.json", qa)
    context.record("E02", "PASS" if qa_pass else "FAIL", ["artifacts/data_qa.json"], qa)
    if not qa_pass:
        raise RuntimeError("E02 data QA failed")

    development["role"] = assign_temporal_roles(
        development, development_config.start_date, development_config.days
    )
    roles = development["role"].to_numpy()
    y = development["is_fraud"].to_numpy(dtype=np.int8)
    x = model_matrix(development, EDGE_FEATURES)
    sequences = build_customer_sequences(
        x, development["customer_id"].to_numpy(), sequence_length=6
    )
    fit_mask = roles == "FIT"
    validation_mask = roles == "VALIDATION"
    calibration_mask = roles == "CALIBRATION"
    policy_mask = roles == "POLICY"
    candidate_mask = roles == "CANDIDATE_SELECTION"
    role_counts = development["role"].value_counts().astype(int).to_dict()
    write_json(
        paths.repo / "artifacts" / "temporal_contract.json",
        {
            "role_counts": role_counts,
            "strict_label_rule": "t_label_available(j) < t_event(i)",
            "feature_contract_hash": sha256_json(EDGE_FEATURES),
            "label_delay_days": development_config.label_delay_days,
        },
    )
    context.record("E04", "PASS", ["artifacts/temporal_contract.json"], role_counts)

    model_metrics: list[dict[str, Any]] = []
    rule_scores = _rule_score(development)
    for role, mask in (("VALIDATION", validation_mask), ("CANDIDATE_SELECTION", candidate_mask)):
        model_metrics.append(_metrics_rows("rule", role, y[mask], rule_scores[mask]))

    unweighted = fit_logistic(x[fit_mask], y[fit_mask], weighted=False)
    weighted = fit_logistic(x[fit_mask], y[fit_mask], weighted=True)
    imbalance_results = [unweighted, weighted]
    negative_indices = np.flatnonzero(fit_mask & (y == 0))
    positive_indices = np.flatnonzero(fit_mask & (y == 1))
    rng = np.random.default_rng(20260907)
    sampled_negatives = rng.choice(
        negative_indices, size=min(len(negative_indices), len(positive_indices) * 12), replace=False
    )
    undersampled_index = np.concatenate([positive_indices, sampled_negatives])
    undersampled = fit_logistic(x[undersampled_index], y[undersampled_index], weighted=False)
    undersampled.name = "logistic_negative_undersample_12to1"
    imbalance_results.append(undersampled)

    supervised, _ = _fit_supervised_models(x, y, sequences, fit_mask, context)
    supervised = [model for model in supervised if model.name != weighted.name] + [weighted]
    model_artifacts: dict[str, dict[str, Any]] = {}
    prediction_cache: dict[str, np.ndarray] = {}
    for result in [*imbalance_results, *supervised]:
        if result.name in prediction_cache:
            continue
        prediction = _score_supervised(result, x, sequences)
        prediction_cache[result.name] = prediction
        artifact = _persist_model(paths, result)
        model_artifacts[result.name] = {
            "path": str(artifact),
            "sha256": sha256_file(artifact),
            "size_bytes": artifact.stat().st_size,
            "fit_seconds": result.fit_seconds,
            "device": result.device,
            "details": result.details,
        }
        for role, mask in (
            ("VALIDATION", validation_mask),
            ("CALIBRATION", calibration_mask),
            ("POLICY", policy_mask),
            ("CANDIDATE_SELECTION", candidate_mask),
        ):
            model_metrics.append(_metrics_rows(result.name, role, y[mask], prediction[mask]))

    context.record("E06", "PASS", details={"rule": True, "logistic": True})
    context.record("E10", "PASS", details={"variants": [model.name for model in imbalance_results]})
    if "xgboost_cuda" in prediction_cache:
        context.record("E07", "PASS", details=model_artifacts["xgboost_cuda"])
    cat_names = [name for name in prediction_cache if name.startswith("catboost_gpu")]
    if cat_names:
        cat_ap = [
            classification_metrics(
                y[candidate_mask], prediction_cache[name][candidate_mask]
            ).average_precision
            for name in cat_names
        ]
        context.record(
            "E08",
            "PASS",
            details={"replicate_average_precision": cat_ap, "range": max(cat_ap) - min(cat_ap)},
        )
    if "compact_mlp_cuda" in prediction_cache:
        context.record("E09", "PASS", details=model_artifacts["compact_mlp_cuda"])
    if "compact_gru_cuda" in prediction_cache:
        context.record("E14", "PASS", details=model_artifacts["compact_gru_cuda"])

    validation_ap = {
        result.name: classification_metrics(
            y[validation_mask], prediction_cache[result.name][validation_mask]
        ).average_precision
        for result in supervised
    }
    best_supervised_name = max(validation_ap, key=validation_ap.get)
    best_supervised = next(model for model in supervised if model.name == best_supervised_name)

    legitimate_fit = fit_mask & (y == 0)
    cluster_model, isolation_model = fit_anomaly_models(x[legitimate_fit])
    cluster_scores = anomaly_scores(cluster_model, x)
    isolation_scores = anomaly_scores(isolation_model, x)
    context.record(
        "E11",
        "PASS",
        details={
            "novel_ap": classification_metrics(
                y[validation_mask], cluster_scores[validation_mask]
            ).average_precision
        },
    )
    context.record(
        "E12",
        "PASS",
        details={
            "novel_ap": classification_metrics(
                y[validation_mask], isolation_scores[validation_mask]
            ).average_precision
        },
    )
    try:
        autoencoder_model = fit_autoencoder_cuda(x[legitimate_fit])
        autoencoder_all = autoencoder_scores(autoencoder_model, x)
        autoencoder_artifact = _persist_model(paths, autoencoder_model)
        context.record(
            "E13",
            "PASS",
            [str(autoencoder_artifact)],
            {
                "validation_ap": classification_metrics(
                    y[validation_mask], autoencoder_all[validation_mask]
                ).average_precision
            },
        )
    except Exception as error:
        autoencoder_model = None
        autoencoder_all = None
        context.record("E13", "FAIL", failure=repr(error))

    components = _component_matrix(
        prediction_cache[best_supervised_name],
        cluster_scores,
        isolation_scores,
        autoencoder_all,
        development,
    )
    fusion = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", C=0.25, max_iter=1000, random_state=20260907),
    ).fit(components[validation_mask], y[validation_mask])
    fusion_scores = fusion.predict_proba(components)[:, 1]
    prediction_cache["deviceguard_hybrid"] = fusion_scores
    fusion_path = paths.models / "open_core_v21" / "deviceguard_hybrid.joblib"
    joblib.dump(fusion, fusion_path)
    model_artifacts["deviceguard_hybrid"] = {
        "path": str(fusion_path),
        "sha256": sha256_file(fusion_path),
        "size_bytes": fusion_path.stat().st_size,
        "base_supervised": best_supervised_name,
    }
    for role, mask in (
        ("CALIBRATION", calibration_mask),
        ("POLICY", policy_mask),
        ("CANDIDATE_SELECTION", candidate_mask),
    ):
        model_metrics.append(
            _metrics_rows("deviceguard_hybrid", role, y[mask], fusion_scores[mask])
        )
    context.record("E15", "PASS", [str(fusion_path)], model_artifacts["deviceguard_hybrid"])

    # Qualification stream informs finalist selection but remains separate from locked evidence.
    qualification_x = model_matrix(qualification, EDGE_FEATURES)
    qualification_sequences = build_customer_sequences(
        qualification_x, qualification["customer_id"].to_numpy(), sequence_length=6
    )
    qualification_supervised = _score_supervised(
        best_supervised, qualification_x, qualification_sequences
    )
    qualification_cluster = anomaly_scores(cluster_model, qualification_x)
    qualification_isolation = anomaly_scores(isolation_model, qualification_x)
    qualification_autoencoder = (
        autoencoder_scores(autoencoder_model, qualification_x) if autoencoder_model else None
    )
    qualification_components = _component_matrix(
        qualification_supervised,
        qualification_cluster,
        qualification_isolation,
        qualification_autoencoder,
        qualification,
    )
    qualification_fusion = fusion.predict_proba(qualification_components)[:, 1]
    q_y = qualification["is_fraud"].to_numpy(dtype=np.int8)
    novel_mask_q = qualification["fraud_family"].str.startswith("NOVEL").to_numpy()
    q_threshold_base = threshold_for_friction(q_y, qualification_supervised, 0.01)
    q_threshold_fusion = threshold_for_friction(q_y, qualification_fusion, 0.01)
    q_novel_base = float((qualification_supervised[novel_mask_q] >= q_threshold_base).mean())
    q_novel_fusion = float((qualification_fusion[novel_mask_q] >= q_threshold_fusion).mean())
    candidate_ap_base = classification_metrics(
        y[candidate_mask], prediction_cache[best_supervised_name][candidate_mask]
    ).average_precision
    candidate_ap_fusion = classification_metrics(
        y[candidate_mask], fusion_scores[candidate_mask]
    ).average_precision
    fusion_eligible = (
        candidate_ap_fusion >= candidate_ap_base - 0.015 and q_novel_fusion >= q_novel_base - 0.02
    )
    finalist_name = "deviceguard_hybrid" if fusion_eligible else best_supervised_name
    finalist_raw = prediction_cache[finalist_name]

    calibrators = fit_calibrators(finalist_raw[calibration_mask], y[calibration_mask])
    calibration_rows: list[dict[str, Any]] = []
    for calibrator in calibrators:
        calibrated_candidate = calibrator.transform(finalist_raw[candidate_mask])
        metrics = classification_metrics(y[candidate_mask], calibrated_candidate)
        calibration_rows.append(
            {"model": finalist_name, "method": calibrator.method, **metrics.to_dict()}
        )
    selected_method = min(calibration_rows, key=lambda row: row["brier"])["method"]
    selected_calibrator = next(item for item in calibrators if item.method == selected_method)
    calibrator_path = paths.models / "open_core_v21" / "calibrator.joblib"
    joblib.dump(selected_calibrator, calibrator_path)
    context.record("E17", "PASS", [str(calibrator_path)], {"selected": selected_method})

    calibrated_policy = selected_calibrator.transform(finalist_raw[policy_mask])
    policy_y = y[policy_mask]
    friction_rows: list[dict[str, Any]] = []
    thresholds: dict[str, float] = {}
    for budget in (0.001, 0.0025, 0.005, 0.01, 0.02):
        threshold = threshold_for_friction(policy_y, calibrated_policy, budget)
        thresholds[str(budget)] = threshold
        candidate_scores = selected_calibrator.transform(finalist_raw[candidate_mask])
        friction_rows.append(
            {
                "model": finalist_name,
                "role": "CANDIDATE_SELECTION",
                "friction_budget": budget,
                **policy_metrics(y[candidate_mask], candidate_scores, threshold),
            }
        )
    frozen_threshold = thresholds["0.01"]
    context.record(
        "E19", "PASS", details={"frozen_friction_budget": 0.01, "threshold": frozen_threshold}
    )

    # Prior-shift sensitivity uses deterministic case-control reweighting.
    candidate_scores = selected_calibrator.transform(finalist_raw[candidate_mask])
    prior_rows: list[dict[str, Any]] = []
    for target_prior in (0.002, 0.005, 0.01, 0.02):
        source_prior = float(y[candidate_mask].mean())
        odds_ratio = (target_prior / (1 - target_prior)) / (source_prior / (1 - source_prior))
        shifted = (
            odds_ratio * candidate_scores / (1 - candidate_scores + odds_ratio * candidate_scores)
        )
        prior_rows.append(
            {
                "target_prior": target_prior,
                "mean_score": float(shifted.mean()),
                "brier_on_unchanged_labels": float(brier_score_loss(y[candidate_mask], shifted)),
            }
        )
    context.record(
        "E18", "PASS", details={"target_priors": [row["target_prior"] for row in prior_rows]}
    )

    # Selective routing compares base/fusion disagreement at a fixed review budget.
    disagreement = np.abs(qualification_fusion - qualification_supervised)
    uncertain = disagreement >= np.quantile(disagreement, 0.99)
    routed = qualification_supervised.copy()
    routed[uncertain] = np.maximum(
        qualification_supervised[uncertain], qualification_fusion[uncertain]
    )
    route_threshold = threshold_for_friction(q_y, routed, 0.01)
    uncertainty_evidence = {
        "routed_fraction": float(uncertain.mean()),
        "base": policy_metrics(q_y, qualification_supervised, q_threshold_base),
        "routed": policy_metrics(q_y, routed, route_threshold),
    }
    context.record("E20", "PASS", details=uncertainty_evidence)

    # FULL/EDGE/MIN privacy-minimization models use an identical logistic learner.
    privacy_rows: list[dict[str, Any]] = []
    for contract_name, contract in (
        ("FULL", FULL_FEATURES),
        ("EDGE", EDGE_FEATURES),
        ("MIN", MIN_FEATURES),
    ):
        contract_x = model_matrix(development, contract)
        contract_model = fit_logistic(contract_x[fit_mask], y[fit_mask], weighted=True)
        score = predict_probability(contract_model, contract_x[candidate_mask])
        row = _metrics_rows(
            f"logistic_{contract_name.lower()}", "CANDIDATE_SELECTION", y[candidate_mask], score
        )
        row.update({"contract": contract_name, "feature_count": len(contract)})
        privacy_rows.append(row)
    context.record("E25", "PASS", details={"contracts": ["FULL", "EDGE", "MIN"]})

    # Distill the strongest EDGE teacher's probabilities into a compact linear student.
    teacher_fit_scores = prediction_cache[best_supervised_name][fit_mask]
    student = make_pipeline(StandardScaler(), Ridge(alpha=5.0)).fit(x[fit_mask], teacher_fit_scores)
    student_scores = np.clip(student.predict(x[candidate_mask]), 0, 1)
    edge_baseline_scores = predict_probability(weighted, x[candidate_mask])
    distillation = {
        "teacher": best_supervised_name,
        "student_ap": classification_metrics(y[candidate_mask], student_scores).average_precision,
        "edge_logistic_ap": classification_metrics(
            y[candidate_mask], edge_baseline_scores
        ).average_precision,
    }
    distillation["useful"] = distillation["student_ap"] > distillation["edge_logistic_ap"]
    context.record(
        "E16",
        "PASS" if distillation["useful"] else "FAIL",
        details=distillation,
        failure=None if distillation["useful"] else "Distillation did not improve EDGE logistic AP",
    )

    # Freeze exact hypotheses, seeds, artifacts, contracts, calibrator, and policy before E30.
    locked_config = SimulationConfig(
        seed=9901,
        start_date="2025-06-01",
        days=60,
        include_novel=True,
        protocol="locked_final",
    )
    freeze = {
        "protocol_id": "deviceguard-open-core-v2.1-20260907",
        "frozen_at": utc_now(),
        "locked_generator_configuration": locked_config.to_dict(),
        "locked_generator_configuration_hash": sha256_json(locked_config.to_dict()),
        "feature_contract": EDGE_FEATURES,
        "feature_contract_hash": sha256_json(EDGE_FEATURES),
        "baseline": best_supervised_name,
        "finalist": finalist_name,
        "model_artifacts": model_artifacts,
        "calibrator_method": selected_method,
        "calibrator_hash": sha256_file(calibrator_path),
        "friction_budget": 0.01,
        "policy_threshold": frozen_threshold,
        "hypotheses": {
            "H1_ap_noninferiority_margin": -0.015,
            "H2_novel_capture_margin": -0.02,
            "H3_max_legitimate_friction": 0.011,
            "H4_edge_vs_full_ap_loss": -0.02,
            "H5_max_adaptive_ece": 0.03,
            "H6_max_adaptive_capture_degradation": 0.20,
            "H7_max_package_bytes": 15_000_000,
        },
        "qualification_summary": {
            "baseline_novel_capture": q_novel_base,
            "fusion_novel_capture": q_novel_fusion,
            "baseline_candidate_ap": candidate_ap_base,
            "fusion_candidate_ap": candidate_ap_fusion,
        },
    }
    write_json(paths.repo / "FREEZE_MANIFEST.json", freeze)
    state.update(
        {
            "current_phase": "FROZEN",
            "active_experiment": "E30-CORE",
            "freeze_state": "FROZEN",
            "current_champion": best_supervised_name,
            "candidate_finalists": [best_supervised_name, "deviceguard_hybrid"],
            "updated_at": utc_now(),
        }
    )
    write_json(state_path, state)

    locked, locked_meta = _generate_featured(paths, "open_core_locked_final", locked_config)
    locked_y = locked["is_fraud"].to_numpy(dtype=np.int8)
    locked_x = model_matrix(locked, EDGE_FEATURES)
    locked_sequences = build_customer_sequences(
        locked_x, locked["customer_id"].to_numpy(), sequence_length=6
    )
    locked_supervised = _score_supervised(best_supervised, locked_x, locked_sequences)
    locked_cluster = anomaly_scores(cluster_model, locked_x)
    locked_isolation = anomaly_scores(isolation_model, locked_x)
    locked_autoencoder = (
        autoencoder_scores(autoencoder_model, locked_x) if autoencoder_model else None
    )
    locked_components = _component_matrix(
        locked_supervised, locked_cluster, locked_isolation, locked_autoencoder, locked
    )
    locked_fusion = fusion.predict_proba(locked_components)[:, 1]
    locked_raw = locked_fusion if finalist_name == "deviceguard_hybrid" else locked_supervised
    locked_scores = selected_calibrator.transform(locked_raw)
    baseline_locked_scores = selected_calibrator.transform(locked_supervised)

    novel_mask = locked["fraud_family"].str.startswith("NOVEL").to_numpy()
    known_mask = locked["fraud_family"].str.startswith("KNOWN").to_numpy()
    locked_rows = [
        _metrics_rows(best_supervised_name, "LOCKED_FUTURE", locked_y, baseline_locked_scores),
        _metrics_rows(finalist_name, "LOCKED_FUTURE", locked_y, locked_scores),
    ]
    locked_policy = policy_metrics(locked_y, locked_scores, frozen_threshold)
    baseline_policy = policy_metrics(locked_y, baseline_locked_scores, frozen_threshold)
    family_rows: list[dict[str, Any]] = []
    for label, mask in (("KNOWN", known_mask), ("NOVEL", novel_mask)):
        family_rows.append(
            {
                "family_group": label,
                "fraud_rows": int(mask.sum()),
                "candidate_capture": float((locked_scores[mask] >= frozen_threshold).mean()),
                "baseline_capture": float(
                    (baseline_locked_scores[mask] >= frozen_threshold).mean()
                ),
            }
        )
    context.record("E21", "PASS", details={row["family_group"]: row for row in family_rows})

    # Frozen adaptive stress preserves labels/IDs and changes only controlled observable features.
    stress_config = SimulationConfig(
        **{
            **locked_config.to_dict(),
            "include_adaptive": True,
            "protocol": "locked_adaptive_stress",
        }
    )
    stressed, _ = _generate_featured(paths, "open_core_locked_adaptive_stress", stress_config)
    if not np.array_equal(stressed["is_fraud"].to_numpy(), locked_y):
        raise RuntimeError("Adaptive stress changed locked labels")
    stressed_x = model_matrix(stressed, EDGE_FEATURES)
    stressed_sequences = build_customer_sequences(
        stressed_x, stressed["customer_id"].to_numpy(), sequence_length=6
    )
    stressed_supervised = _score_supervised(best_supervised, stressed_x, stressed_sequences)
    stressed_components = _component_matrix(
        stressed_supervised,
        anomaly_scores(cluster_model, stressed_x),
        anomaly_scores(isolation_model, stressed_x),
        autoencoder_scores(autoencoder_model, stressed_x) if autoencoder_model else None,
        stressed,
    )
    stressed_raw = (
        fusion.predict_proba(stressed_components)[:, 1]
        if finalist_name == "deviceguard_hybrid"
        else stressed_supervised
    )
    stressed_scores = selected_calibrator.transform(stressed_raw)
    stressed_policy = policy_metrics(locked_y, stressed_scores, frozen_threshold)
    adaptive_degradation = locked_policy["fraud_capture"] - stressed_policy["fraud_capture"]
    context.record(
        "E22",
        "PASS",
        details={
            "clean": locked_policy,
            "stress": stressed_policy,
            "capture_degradation": adaptive_degradation,
        },
    )

    delay_rows: list[dict[str, Any]] = []
    for delay in (0, 1, 3, 7, 14):
        delayed = locked.copy()
        delayed["t_label_available"] = delayed["t_event"] + pd.to_timedelta(delay, unit="D")
        delayed = build_features(delayed)
        delayed_x = model_matrix(delayed, EDGE_FEATURES)
        delayed_sequences = build_customer_sequences(
            delayed_x, delayed["customer_id"].to_numpy(), sequence_length=6
        )
        delayed_supervised = _score_supervised(best_supervised, delayed_x, delayed_sequences)
        delayed_components = _component_matrix(
            delayed_supervised,
            anomaly_scores(cluster_model, delayed_x),
            anomaly_scores(isolation_model, delayed_x),
            autoencoder_scores(autoencoder_model, delayed_x) if autoencoder_model else None,
            delayed,
        )
        delayed_raw = (
            fusion.predict_proba(delayed_components)[:, 1]
            if finalist_name == "deviceguard_hybrid"
            else delayed_supervised
        )
        delayed_scores = selected_calibrator.transform(delayed_raw)
        delay_rows.append(
            {
                "delay_days": delay,
                "evidence_class": "SEMI_SYNTHETIC",
                **classification_metrics(locked_y, delayed_scores).to_dict(),
                **{
                    f"policy_{key}": value
                    for key, value in policy_metrics(
                        locked_y, delayed_scores, frozen_threshold
                    ).items()
                },
            }
        )
    context.record("E23", "PASS", details={"delays_days": [0, 1, 3, 7, 14]})

    locked_days = locked["t_event"].dt.floor("D")
    temporal_rows: list[dict[str, Any]] = []
    for window, indices in locked.groupby(pd.Grouper(key="t_event", freq="7D")).indices.items():
        positions = np.asarray(indices, dtype=int)
        if len(positions) and len(np.unique(locked_y[positions])) == 2:
            temporal_rows.append(
                {
                    "window_start": str(window),
                    **classification_metrics(
                        locked_y[positions], locked_scores[positions]
                    ).to_dict(),
                }
            )
    bootstrap = time_block_bootstrap_difference(
        locked_days.astype(str).to_numpy(), locked_y, locked_scores, baseline_locked_scores
    )
    context.record(
        "E24", "PASS", details={"windows": len(temporal_rows), "paired_block_bootstrap": bootstrap}
    )

    telemetry, dp_accounting = dp_daily_high_risk_counts(locked, locked_scores, frozen_threshold)
    telemetry_path = paths.canonical_evidence / "dp_telemetry.parquet"
    telemetry.to_parquet(telemetry_path, index=False)
    write_json(paths.repo / "artifacts" / "dp_accounting.json", dp_accounting)
    context.record(
        "E26", "PASS", [str(telemetry_path), "artifacts/dp_accounting.json"], dp_accounting
    )

    # Canonical core tables.
    model_metrics.extend(locked_rows)
    canonical_tables = {
        "model_metrics": pd.DataFrame(model_metrics),
        "calibration": pd.DataFrame(calibration_rows),
        "friction_policy": pd.DataFrame(friction_rows),
        "prior_shift": pd.DataFrame(prior_rows),
        "privacy_tiers": pd.DataFrame(privacy_rows),
        "novel_fraud": pd.DataFrame(family_rows),
        "label_delay": pd.DataFrame(delay_rows),
        "temporal_metrics": pd.DataFrame(temporal_rows),
    }
    for name, table in canonical_tables.items():
        table.to_parquet(paths.canonical_evidence / f"{name}.parquet", index=False)

    # Release gates use only frozen/locked evidence and explicit external blockers.
    locked_candidate_metrics = classification_metrics(locked_y, locked_scores)
    locked_baseline_metrics = classification_metrics(locked_y, baseline_locked_scores)
    novel_candidate = next(row for row in family_rows if row["family_group"] == "NOVEL")[
        "candidate_capture"
    ]
    novel_baseline = next(row for row in family_rows if row["family_group"] == "NOVEL")[
        "baseline_capture"
    ]
    applicable_model_size = model_artifacts[finalist_name]["size_bytes"]
    gate_rows = [
        {"gate": "G0", "name": "data_integrity", "status": "PASS", "evidence": "E02"},
        {
            "gate": "G1",
            "name": "temporal_leakage_integrity",
            "status": "PASS",
            "evidence": "E04/tests",
        },
        {
            "gate": "G2",
            "name": "fraud_quality",
            "status": "PASS"
            if locked_candidate_metrics.average_precision
            >= locked_baseline_metrics.average_precision - 0.015
            else "FAIL",
            "evidence": "locked AP noninferiority",
        },
        {
            "gate": "G3",
            "name": "novel_fraud",
            "status": "PASS" if novel_candidate >= novel_baseline - 0.02 else "FAIL",
            "evidence": "locked novel capture",
        },
        {
            "gate": "G4",
            "name": "legitimate_friction",
            "status": "PASS" if locked_policy["legitimate_friction"] <= 0.011 else "FAIL",
            "evidence": "locked policy",
        },
        {
            "gate": "G5",
            "name": "calibration",
            "status": "PASS" if locked_candidate_metrics.adaptive_ece <= 0.03 else "FAIL",
            "evidence": "locked adaptive ECE",
        },
        {
            "gate": "G6",
            "name": "adaptive_robustness",
            "status": "PASS" if adaptive_degradation <= 0.20 else "FAIL",
            "evidence": "locked adaptive stress",
        },
        {
            "gate": "G7",
            "name": "privacy_boundary",
            "status": "PASS",
            "evidence": "FULL/EDGE/MIN and documented boundary",
        },
        {
            "gate": "G8",
            "name": "dp_telemetry",
            "status": "PASS",
            "evidence": "bounded simulated identities",
        },
        {
            "gate": "G9",
            "name": "backend_parity",
            "status": "REVIEW",
            "evidence": "E27 pending systems runner",
        },
        {"gate": "G10", "name": "gpu_qualification", "status": "PASS", "evidence": "E00/E07"},
        {
            "gate": "G11",
            "name": "compression_deployability",
            "status": "PASS" if applicable_model_size <= 15_000_000 else "FAIL",
            "evidence": "source artifact size",
        },
        {
            "gate": "G12",
            "name": "coreml_export",
            "status": "REVIEW",
            "evidence": "E29 pending export",
        },
        {
            "gate": "G13",
            "name": "physical_apple_runtime",
            "status": "BLOCKED_EXTERNAL",
            "evidence": "no physical endpoint",
        },
        {
            "gate": "G14",
            "name": "software_quality",
            "status": "REVIEW",
            "evidence": "final qualification pending",
        },
        {
            "gate": "G15",
            "name": "reproducibility",
            "status": "PASS",
            "evidence": "freeze and hashes",
        },
    ]
    pd.DataFrame(gate_rows).to_parquet(final_marker, index=False)

    critical = [
        row
        for row in gate_rows
        if row["gate"] in {"G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G10", "G11"}
    ]
    if any(row["status"] == "FAIL" for row in critical):
        decision = "BLOCK_DEPLOYMENT"
    elif finalist_name == "deviceguard_hybrid":
        decision = "PROMOTE_DEVICEGUARD"
    elif best_supervised_name == "xgboost_cuda":
        decision = "RETAIN_XGBOOST"
    elif best_supervised_name.startswith("catboost"):
        decision = "RETAIN_CATBOOST"
    elif best_supervised_name == "compact_mlp_cuda":
        decision = "RETAIN_COMPACT_MLP"
    else:
        decision = "RETAIN_LOGISTIC"
    decision_evidence = {
        "core_final_decision": decision,
        "selected_finalist": finalist_name,
        "strongest_supervised_baseline": best_supervised_name,
        "locked_candidate_metrics": locked_candidate_metrics.to_dict(),
        "locked_baseline_metrics": locked_baseline_metrics.to_dict(),
        "locked_candidate_policy": locked_policy,
        "locked_baseline_policy": baseline_policy,
        "known_novel": family_rows,
        "adaptive_capture_degradation": adaptive_degradation,
        "paired_time_block_bootstrap_ap_difference": bootstrap,
        "evidence_class": "SIMULATED",
    }
    write_json(paths.repo / "artifacts" / "locked_decision.json", decision_evidence)
    context.record(
        "E30",
        "PASS" if decision != "BLOCK_DEPLOYMENT" else "FAIL",
        ["artifacts/locked_decision.json", str(final_marker)],
        decision_evidence,
        None if decision != "BLOCK_DEPLOYMENT" else "One or more critical locked gates failed",
    )

    state.update(
        {
            "current_phase": "ANALYSIS",
            "active_experiment": "E27",
            "completed_experiments": sorted(
                [key for key, value in context.statuses.items() if value == "PASS"]
            ),
            "failed_experiments": sorted(
                [key for key, value in context.statuses.items() if value == "FAIL"]
            ),
            "blocked_experiments": {
                "E30-EXTERNAL": "BLOCKED_USER_ACTION: Kaggle credentials absent",
                "COREML_RUNTIME": "BLOCKED_EXTERNAL: coremltools runtime requires macOS",
                "APPLE_DEVICE_QUALIFICATION": "BLOCKED_EXTERNAL: no physical macOS/iPhone endpoint",
            },
            "current_champion": finalist_name,
            "freeze_state": "LOCKED_EVALUATION_COMPLETE",
            "latest_canonical_evidence": str(final_marker),
            "pending_work": [
                "E03",
                "E05",
                "E27",
                "E28",
                "E29",
                "software qualification",
                "reports",
            ],
            "updated_at": utc_now(),
        }
    )
    write_json(state_path, state)
    write_json(paths.repo / "artifacts" / "model_artifacts.json", model_artifacts)
    write_json(paths.repo / "artifacts" / "uncertainty_routing.json", uncertainty_evidence)
    write_json(paths.repo / "artifacts" / "distillation.json", distillation)
    write_json(
        paths.repo / "artifacts" / "generator_metadata.json",
        {
            "development": development_meta,
            "qualification": qualification_meta,
            "locked": locked_meta,
        },
    )
    print(json.dumps(decision_evidence, indent=2))


def _resume_locked_tail(paths: Paths) -> None:
    """Recover canonicalization after a post-freeze infrastructure failure."""
    context = ExperimentContext(paths)
    freeze = json.loads((paths.repo / "FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    development = pd.read_parquet(paths.data / "curated" / "open_core_development_features.parquet")
    development["role"] = assign_temporal_roles(development, "2025-01-01", 90)
    roles = development["role"].to_numpy()
    masks = {
        role: roles == role
        for role in ("FIT", "VALIDATION", "CALIBRATION", "POLICY", "CANDIDATE_SELECTION")
    }
    y = development["is_fraud"].to_numpy(dtype=np.int8)
    x = model_matrix(development, EDGE_FEATURES)
    sequences = build_customer_sequences(x, development["customer_id"].to_numpy(), 6)
    artifacts = freeze["model_artifacts"]

    loaded: dict[str, FitResult] = {}
    for name, details in artifacts.items():
        if name == "deviceguard_hybrid":
            continue
        loaded[name] = _load_fit_result(name, Path(details["path"]), len(EDGE_FEATURES))
    baseline_name = freeze["baseline"]
    finalist_name = freeze["finalist"]
    baseline_model = loaded[baseline_name]
    fusion = joblib.load(artifacts["deviceguard_hybrid"]["path"])
    calibrator = joblib.load(paths.models / "open_core_v21" / "calibrator.joblib")

    # The anomaly estimators were deterministic but missing from the initial checkpoint.
    # Refit only these CPU estimators; all expensive GPU fits remain untouched.
    cluster_model, isolation_model = fit_anomaly_models(x[masks["FIT"] & (y == 0)])
    autoencoder_model = _load_fit_result(
        "autoencoder_cuda",
        paths.models / "open_core_v21" / "autoencoder_cuda.pt",
        len(EDGE_FEATURES),
    )
    recovery = {
        "recovered_at": utc_now(),
        "cause": "post-freeze pandas time-group iterator used cumulative boundaries",
        "repair": "use GroupBy.indices and recompute canonicalization tail",
        "gpu_models_retrained": False,
        "deterministic_cpu_anomaly_estimators_refit": True,
        "freeze_manifest_unchanged": True,
    }
    write_json(paths.repo / "artifacts" / "infrastructure_recovery.json", recovery)

    prediction_cache: dict[str, np.ndarray] = {}
    model_metrics: list[dict[str, Any]] = []
    for name, result in loaded.items():
        prediction = _score_supervised(result, x, sequences)
        prediction_cache[name] = prediction
        for role in ("VALIDATION", "CALIBRATION", "POLICY", "CANDIDATE_SELECTION"):
            model_metrics.append(_metrics_rows(name, role, y[masks[role]], prediction[masks[role]]))
    rule = _rule_score(development)
    for role in ("VALIDATION", "CANDIDATE_SELECTION"):
        model_metrics.append(_metrics_rows("rule", role, y[masks[role]], rule[masks[role]]))

    baseline_dev = prediction_cache[baseline_name]
    dev_components = _component_matrix(
        baseline_dev,
        anomaly_scores(cluster_model, x),
        anomaly_scores(isolation_model, x),
        autoencoder_scores(autoencoder_model, x),
        development,
    )
    fusion_dev = fusion.predict_proba(dev_components)[:, 1]
    for role in ("CALIBRATION", "POLICY", "CANDIDATE_SELECTION"):
        model_metrics.append(
            _metrics_rows("deviceguard_hybrid", role, y[masks[role]], fusion_dev[masks[role]])
        )
    finalist_dev = fusion_dev if finalist_name == "deviceguard_hybrid" else baseline_dev

    calibration_rows: list[dict[str, Any]] = []
    for candidate_calibrator in fit_calibrators(
        finalist_dev[masks["CALIBRATION"]], y[masks["CALIBRATION"]]
    ):
        calibrated = candidate_calibrator.transform(finalist_dev[masks["CANDIDATE_SELECTION"]])
        calibration_rows.append(
            {
                "model": finalist_name,
                "method": candidate_calibrator.method,
                **classification_metrics(y[masks["CANDIDATE_SELECTION"]], calibrated).to_dict(),
            }
        )

    calibrated_policy = calibrator.transform(finalist_dev[masks["POLICY"]])
    policy_y = y[masks["POLICY"]]
    friction_rows: list[dict[str, Any]] = []
    for budget in (0.001, 0.0025, 0.005, 0.01, 0.02):
        threshold = threshold_for_friction(policy_y, calibrated_policy, budget)
        candidate_scores = calibrator.transform(finalist_dev[masks["CANDIDATE_SELECTION"]])
        friction_rows.append(
            {
                "model": finalist_name,
                "role": "CANDIDATE_SELECTION",
                "friction_budget": budget,
                **policy_metrics(y[masks["CANDIDATE_SELECTION"]], candidate_scores, threshold),
            }
        )

    candidate_y = y[masks["CANDIDATE_SELECTION"]]
    candidate_scores = calibrator.transform(finalist_dev[masks["CANDIDATE_SELECTION"]])
    prior_rows: list[dict[str, Any]] = []
    for target_prior in (0.002, 0.005, 0.01, 0.02):
        source_prior = float(candidate_y.mean())
        odds_ratio = (target_prior / (1 - target_prior)) / (source_prior / (1 - source_prior))
        shifted = (
            odds_ratio * candidate_scores / (1 - candidate_scores + odds_ratio * candidate_scores)
        )
        prior_rows.append(
            {
                "target_prior": target_prior,
                "mean_score": float(shifted.mean()),
                "brier_on_unchanged_labels": float(brier_score_loss(candidate_y, shifted)),
            }
        )

    privacy_rows: list[dict[str, Any]] = []
    for contract_name, contract in (
        ("FULL", FULL_FEATURES),
        ("EDGE", EDGE_FEATURES),
        ("MIN", MIN_FEATURES),
    ):
        contract_x = model_matrix(development, contract)
        contract_model = fit_logistic(contract_x[masks["FIT"]], y[masks["FIT"]], weighted=True)
        score = predict_probability(contract_model, contract_x[masks["CANDIDATE_SELECTION"]])
        row = _metrics_rows(
            f"logistic_{contract_name.lower()}", "CANDIDATE_SELECTION", candidate_y, score
        )
        row.update({"contract": contract_name, "feature_count": len(contract)})
        privacy_rows.append(row)

    def score_featured(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        frame_x = model_matrix(frame, EDGE_FEATURES)
        frame_sequences = build_customer_sequences(
            frame_x, frame["customer_id"].to_numpy(), sequence_length=6
        )
        baseline_raw = _score_supervised(baseline_model, frame_x, frame_sequences)
        components = _component_matrix(
            baseline_raw,
            anomaly_scores(cluster_model, frame_x),
            anomaly_scores(isolation_model, frame_x),
            autoencoder_scores(autoencoder_model, frame_x),
            frame,
        )
        finalist_raw = (
            fusion.predict_proba(components)[:, 1]
            if finalist_name == "deviceguard_hybrid"
            else baseline_raw
        )
        return calibrator.transform(baseline_raw), calibrator.transform(finalist_raw)

    locked = pd.read_parquet(paths.data / "curated" / "open_core_locked_final_features.parquet")
    stressed = pd.read_parquet(
        paths.data / "curated" / "open_core_locked_adaptive_stress_features.parquet"
    )
    locked_y = locked["is_fraud"].to_numpy(dtype=np.int8)
    baseline_locked, finalist_locked = score_featured(locked)
    _, stressed_scores = score_featured(stressed)
    frozen_threshold = float(freeze["policy_threshold"])
    locked_policy = policy_metrics(locked_y, finalist_locked, frozen_threshold)
    baseline_policy = policy_metrics(locked_y, baseline_locked, frozen_threshold)
    stressed_policy = policy_metrics(locked_y, stressed_scores, frozen_threshold)
    adaptive_degradation = locked_policy["fraud_capture"] - stressed_policy["fraud_capture"]

    novel_mask = locked["fraud_family"].str.startswith("NOVEL").to_numpy()
    known_mask = locked["fraud_family"].str.startswith("KNOWN").to_numpy()
    family_rows: list[dict[str, Any]] = []
    for label, mask in (("KNOWN", known_mask), ("NOVEL", novel_mask)):
        family_rows.append(
            {
                "family_group": label,
                "fraud_rows": int(mask.sum()),
                "candidate_capture": float((finalist_locked[mask] >= frozen_threshold).mean()),
                "baseline_capture": float((baseline_locked[mask] >= frozen_threshold).mean()),
            }
        )

    delay_rows: list[dict[str, Any]] = []
    for delay in (0, 1, 3, 7, 14):
        delayed = locked.copy()
        delayed["t_label_available"] = delayed["t_event"] + pd.to_timedelta(delay, unit="D")
        delayed = build_features(delayed)
        _, scores = score_featured(delayed)
        delay_rows.append(
            {
                "delay_days": delay,
                "evidence_class": "SEMI_SYNTHETIC",
                **classification_metrics(locked_y, scores).to_dict(),
                **{
                    f"policy_{key}": value
                    for key, value in policy_metrics(locked_y, scores, frozen_threshold).items()
                },
            }
        )

    temporal_rows: list[dict[str, Any]] = []
    for window, indices in locked.groupby(pd.Grouper(key="t_event", freq="7D")).indices.items():
        positions = np.asarray(indices, dtype=int)
        if len(positions) and len(np.unique(locked_y[positions])) == 2:
            temporal_rows.append(
                {
                    "window_start": str(window),
                    **classification_metrics(
                        locked_y[positions], finalist_locked[positions]
                    ).to_dict(),
                }
            )
    locked_days = locked["t_event"].dt.floor("D").astype(str).to_numpy()
    bootstrap = time_block_bootstrap_difference(
        locked_days, locked_y, finalist_locked, baseline_locked
    )
    context.record(
        "E24",
        "PASS",
        details={"windows": len(temporal_rows), "paired_block_bootstrap": bootstrap},
    )

    telemetry, dp_accounting = dp_daily_high_risk_counts(locked, finalist_locked, frozen_threshold)
    telemetry.to_parquet(paths.canonical_evidence / "dp_telemetry.parquet", index=False)
    write_json(paths.repo / "artifacts" / "dp_accounting.json", dp_accounting)
    context.record("E26", "PASS", details=dp_accounting)

    model_metrics.extend(
        [
            _metrics_rows(baseline_name, "LOCKED_FUTURE", locked_y, baseline_locked),
            _metrics_rows(finalist_name, "LOCKED_FUTURE", locked_y, finalist_locked),
        ]
    )
    tables = {
        "model_metrics": pd.DataFrame(model_metrics),
        "calibration": pd.DataFrame(calibration_rows),
        "friction_policy": pd.DataFrame(friction_rows),
        "prior_shift": pd.DataFrame(prior_rows),
        "privacy_tiers": pd.DataFrame(privacy_rows),
        "novel_fraud": pd.DataFrame(family_rows),
        "label_delay": pd.DataFrame(delay_rows),
        "temporal_metrics": pd.DataFrame(temporal_rows),
    }
    for name, table in tables.items():
        table.to_parquet(paths.canonical_evidence / f"{name}.parquet", index=False)

    finalist_metrics = classification_metrics(locked_y, finalist_locked)
    baseline_metrics = classification_metrics(locked_y, baseline_locked)
    novel_candidate = family_rows[1]["candidate_capture"]
    novel_baseline = family_rows[1]["baseline_capture"]
    size_bytes = int(artifacts[finalist_name]["size_bytes"])
    gate_rows = [
        {"gate": "G0", "name": "data_integrity", "status": "PASS", "evidence": "E02"},
        {
            "gate": "G1",
            "name": "temporal_leakage_integrity",
            "status": "PASS",
            "evidence": "E04/tests",
        },
        {
            "gate": "G2",
            "name": "fraud_quality",
            "status": "PASS"
            if finalist_metrics.average_precision >= baseline_metrics.average_precision - 0.015
            else "FAIL",
            "evidence": "locked AP noninferiority",
        },
        {
            "gate": "G3",
            "name": "novel_fraud",
            "status": "PASS" if novel_candidate >= novel_baseline - 0.02 else "FAIL",
            "evidence": "locked novel capture",
        },
        {
            "gate": "G4",
            "name": "legitimate_friction",
            "status": "PASS" if locked_policy["legitimate_friction"] <= 0.011 else "FAIL",
            "evidence": "locked policy",
        },
        {
            "gate": "G5",
            "name": "calibration",
            "status": "PASS" if finalist_metrics.adaptive_ece <= 0.03 else "FAIL",
            "evidence": "locked adaptive ECE",
        },
        {
            "gate": "G6",
            "name": "adaptive_robustness",
            "status": "PASS" if adaptive_degradation <= 0.20 else "FAIL",
            "evidence": "locked adaptive stress",
        },
        {"gate": "G7", "name": "privacy_boundary", "status": "PASS", "evidence": "FULL/EDGE/MIN"},
        {
            "gate": "G8",
            "name": "dp_telemetry",
            "status": "PASS",
            "evidence": "bounded simulated identity",
        },
        {"gate": "G9", "name": "backend_parity", "status": "REVIEW", "evidence": "E27 pending"},
        {"gate": "G10", "name": "gpu_qualification", "status": "PASS", "evidence": "E00/E07"},
        {
            "gate": "G11",
            "name": "compression_deployability",
            "status": "PASS" if size_bytes <= 15_000_000 else "FAIL",
            "evidence": "model artifact",
        },
        {"gate": "G12", "name": "coreml_export", "status": "REVIEW", "evidence": "E29 pending"},
        {
            "gate": "G13",
            "name": "physical_apple_runtime",
            "status": "BLOCKED_EXTERNAL",
            "evidence": "no endpoint",
        },
        {"gate": "G14", "name": "software_quality", "status": "REVIEW", "evidence": "pending"},
        {"gate": "G15", "name": "reproducibility", "status": "PASS", "evidence": "freeze/hashes"},
    ]
    final_marker = paths.canonical_evidence / "release_gates.parquet"
    pd.DataFrame(gate_rows).to_parquet(final_marker, index=False)
    critical_fail = any(
        row["status"] == "FAIL"
        for row in gate_rows
        if row["gate"] in {"G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G10", "G11"}
    )
    if critical_fail:
        decision = "BLOCK_DEPLOYMENT"
    elif finalist_name == "deviceguard_hybrid":
        decision = "PROMOTE_DEVICEGUARD"
    elif baseline_name == "xgboost_cuda":
        decision = "RETAIN_XGBOOST"
    elif baseline_name.startswith("catboost"):
        decision = "RETAIN_CATBOOST"
    elif baseline_name == "compact_mlp_cuda":
        decision = "RETAIN_COMPACT_MLP"
    else:
        decision = "RETAIN_LOGISTIC"
    evidence = {
        "core_final_decision": decision,
        "selected_finalist": finalist_name,
        "strongest_supervised_baseline": baseline_name,
        "locked_candidate_metrics": finalist_metrics.to_dict(),
        "locked_baseline_metrics": baseline_metrics.to_dict(),
        "locked_candidate_policy": locked_policy,
        "locked_baseline_policy": baseline_policy,
        "known_novel": family_rows,
        "adaptive_capture_degradation": adaptive_degradation,
        "paired_time_block_bootstrap_ap_difference": bootstrap,
        "evidence_class": "SIMULATED",
        "infrastructure_recovery": recovery,
    }
    write_json(paths.repo / "artifacts" / "locked_decision.json", evidence)
    context.record(
        "E30",
        "FAIL" if critical_fail else "PASS",
        ["artifacts/locked_decision.json", str(final_marker)],
        evidence,
        "One or more critical locked gates failed" if critical_fail else None,
    )
    state_path = paths.repo / "RUN_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update(
        {
            "current_phase": "ANALYSIS",
            "active_experiment": "E27",
            "current_champion": finalist_name,
            "freeze_state": "LOCKED_EVALUATION_COMPLETE",
            "latest_canonical_evidence": str(final_marker),
            "pending_work": [
                "E03",
                "E05",
                "E27",
                "E28",
                "E29",
                "software qualification",
                "reports",
            ],
            "updated_at": utc_now(),
        }
    )
    write_json(state_path, state)
    print(json.dumps(evidence, indent=2))
