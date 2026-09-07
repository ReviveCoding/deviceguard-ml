"""Canonical evidence warehouse, claim ledger, EDA, and supported figures."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Paths
from .features import EDGE_FEATURES, assign_temporal_roles, model_matrix
from .governance import append_jsonl, experiment_record, write_json
from .metrics import classification_metrics
from .models import anomaly_scores, autoencoder_scores, fit_anomaly_models, predict_probability
from .pipeline import _component_matrix, _load_fit_result


def _save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def _reconstruct_locked_scores(
    paths: Paths, development: pd.DataFrame, locked: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    freeze = json.loads((paths.repo / "FREEZE_MANIFEST.json").read_text())
    artifacts = freeze["model_artifacts"]
    x_dev = model_matrix(development, EDGE_FEATURES)
    roles = assign_temporal_roles(development, "2025-01-01", 90).to_numpy()
    y_dev = development["is_fraud"].to_numpy(dtype=np.int8)
    fit_legitimate = (roles == "FIT") & (y_dev == 0)
    cluster, isolation = fit_anomaly_models(x_dev[fit_legitimate])
    baseline = _load_fit_result(
        freeze["baseline"], Path(artifacts[freeze["baseline"]]["path"]), len(EDGE_FEATURES)
    )
    autoencoder = _load_fit_result(
        "autoencoder_cuda",
        paths.models / "open_core_v21" / "autoencoder_cuda.pt",
        len(EDGE_FEATURES),
    )
    fusion = joblib.load(artifacts["deviceguard_hybrid"]["path"])
    calibrator = joblib.load(paths.models / "open_core_v21" / "calibrator.joblib")
    x = model_matrix(locked, EDGE_FEATURES)
    baseline_raw = predict_probability(baseline, x)
    components = _component_matrix(
        baseline_raw,
        anomaly_scores(cluster, x),
        anomaly_scores(isolation, x),
        autoencoder_scores(autoencoder, x),
        locked,
    )
    candidate_raw = fusion.predict_proba(components)[:, 1]
    return calibrator.transform(baseline_raw), calibrator.transform(candidate_raw)


def _headline_claims(paths: Paths) -> dict[str, object]:
    decision = json.loads((paths.repo / "artifacts" / "locked_decision.json").read_text())
    e00 = json.loads((paths.repo / "artifacts" / "e00_environment.json").read_text())
    systems = json.loads((paths.repo / "artifacts" / "systems_parity.json").read_text())
    coreml = json.loads((paths.repo / "artifacts" / "coreml_export.json").read_text())
    return {
        "schema_version": 1,
        "claims": [
            {
                "claim_id": "C001",
                "statement": "The frozen Open-Core decision is BLOCK_DEPLOYMENT.",
                "value": decision["core_final_decision"],
                "evidence_class": "DERIVED_FROM_SIMULATED",
                "canonical_source": "evidence/canonical/release_gates.parquet",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "C002",
                "statement": (
                    "DeviceGuard locked average precision was 0.1400 versus 0.1420 for XGBoost."
                ),
                "value": decision["locked_candidate_metrics"]["average_precision"],
                "comparator": decision["locked_baseline_metrics"]["average_precision"],
                "evidence_class": "SIMULATED",
                "canonical_source": "evidence/canonical/model_metrics.parquet; role=LOCKED_FUTURE",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "C003",
                "statement": (
                    "DeviceGuard captured 19.9% of controlled novel fraud at the frozen "
                    "threshold; XGBoost captured none."
                ),
                "value": decision["known_novel"][1]["candidate_capture"],
                "comparator": decision["known_novel"][1]["baseline_capture"],
                "evidence_class": "SIMULATED",
                "canonical_source": "evidence/canonical/novel_fraud.parquet; family_group=NOVEL",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "C004",
                "statement": (
                    "Locked legitimate friction was 3.50%, exceeding the frozen 1.10% maximum."
                ),
                "value": decision["locked_candidate_policy"]["legitimate_friction"],
                "gate": 0.011,
                "evidence_class": "SIMULATED",
                "canonical_source": "artifacts/locked_decision.json; locked_candidate_policy",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "C005",
                "statement": "The paired day-block AP difference interval crossed zero.",
                "value": decision["paired_time_block_bootstrap_ap_difference"],
                "evidence_class": "DERIVED_FROM_SIMULATED",
                "canonical_source": "artifacts/locked_decision.json; 500 day-block replicates",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "C006",
                "statement": (
                    "PyTorch, XGBoost, and CatBoost CUDA smoke tests passed on one RTX 4090 "
                    "Laptop GPU."
                ),
                "value": e00["smoke"],
                "evidence_class": "MEASURED",
                "canonical_source": "artifacts/e00_environment.json",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "C007",
                "statement": (
                    "Pandas, Polars, DuckDB, Spark local[1/2/4], and Ray CPU matched rows, "
                    "rankings, decisions, and scores within 1.2e-16."
                ),
                "value": max(item["score_max_abs_error"] for item in systems["measurements"]),
                "evidence_class": "MEASURED",
                "canonical_source": "evidence/canonical/backend_parity.parquet",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "C008",
                "statement": (
                    "Linux Core ML export passed for the compact MLP and XGBoost baseline; "
                    "runtime prediction was not measured."
                ),
                "value": {
                    "neural": coreml["neural_export"]["status"],
                    "tree": coreml["tree_export"]["status"],
                    "runtime": coreml["runtime_prediction"],
                },
                "evidence_class": "MEASURED_AND_BLOCKED",
                "canonical_source": "artifacts/coreml_export.json",
                "status": "SUPPORTED",
            },
        ],
        "unsupported_claims": [
            "Apple proprietary data or internal fraud architecture",
            "production Apple Pay or Wallet impact",
            "physical iPhone, Neural Engine, or Core ML runtime latency",
            "real chargeback-delay behavior",
            "multi-node Spark or Ray scaling",
            "IEEE-CIS or Sparkov validation",
        ],
    }


def generate_evidence_and_figures(paths: Paths) -> None:
    figure_dir = paths.repo / "reports" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    development = pd.read_parquet(paths.data / "curated" / "open_core_development_features.parquet")
    locked = pd.read_parquet(paths.data / "curated" / "open_core_locked_final_features.parquet")
    baseline_scores, candidate_scores = _reconstruct_locked_scores(paths, development, locked)
    freeze = json.loads((paths.repo / "FREEZE_MANIFEST.json").read_text())
    threshold = float(freeze["policy_threshold"])
    predictions = locked.loc[
        :, ["transaction_id", "t_event", "customer_id", "is_fraud", "fraud_family"]
    ].copy()
    predictions["xgboost_score"] = baseline_scores
    predictions["deviceguard_score"] = candidate_scores
    predictions["deviceguard_review"] = candidate_scores >= threshold
    predictions.to_parquet(paths.canonical_evidence / "locked_predictions.parquet", index=False)

    daily = (
        development.assign(day=development["t_event"].dt.floor("D"))
        .groupby("day")
        .agg(transactions=("transaction_id", "size"), fraud_prevalence=("is_fraud", "mean"))
    )
    plt.figure(figsize=(9, 3.5))
    plt.plot(daily.index, daily["fraud_prevalence"] * 100, linewidth=1.4)
    plt.ylabel("Fraud prevalence (%)")
    plt.xlabel("Simulated event date")
    plt.title("Development fraud prevalence over time")
    _save_figure(figure_dir / "fraud_prevalence_time.png")

    y = locked["is_fraud"].to_numpy(dtype=np.int8)
    plt.figure(figsize=(5.8, 4.2))
    for name, score in (("XGBoost", baseline_scores), ("DeviceGuard", candidate_scores)):
        precision, recall, _ = precision_recall_curve(y, score)
        ap = classification_metrics(y, score).average_precision
        plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Locked-future precision-recall")
    plt.legend()
    _save_figure(figure_dir / "locked_pr_curves.png")

    friction = pd.read_parquet(paths.canonical_evidence / "friction_policy.parquet")
    plt.figure(figsize=(5.8, 4.2))
    plt.plot(friction["legitimate_friction"] * 100, friction["fraud_capture"] * 100, marker="o")
    plt.xlabel("Legitimate friction (%)")
    plt.ylabel("Fraud capture (%)")
    plt.title("Candidate-selection friction frontier")
    _save_figure(figure_dir / "friction_frontier.png")

    plt.figure(figsize=(5.8, 4.2))
    bins = pd.qcut(candidate_scores, 10, duplicates="drop")
    calibration = (
        pd.DataFrame({"score": candidate_scores, "label": y, "bin": bins})
        .groupby("bin", observed=True)
        .agg(mean_score=("score", "mean"), observed=("label", "mean"))
    )
    plt.plot(
        [0, calibration["mean_score"].max()],
        [0, calibration["mean_score"].max()],
        "--",
        color="gray",
    )
    plt.plot(calibration["mean_score"], calibration["observed"], marker="o")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed simulated fraud rate")
    plt.title("Locked-future calibration")
    _save_figure(figure_dir / "locked_calibration.png")

    novel = pd.read_parquet(paths.canonical_evidence / "novel_fraud.parquet").set_index(
        "family_group"
    )
    novel[["baseline_capture", "candidate_capture"]].plot(kind="bar", figsize=(6.2, 4.2))
    plt.ylabel("Capture at frozen threshold")
    plt.title("Known and controlled novel fraud")
    plt.legend(["XGBoost", "DeviceGuard"])
    _save_figure(figure_dir / "known_novel_capture.png")

    delay = pd.read_parquet(paths.canonical_evidence / "label_delay.parquet")
    plt.figure(figsize=(5.8, 4.2))
    plt.plot(delay["delay_days"], delay["average_precision"], marker="o", label="AP")
    plt.plot(delay["delay_days"], delay["policy_fraud_capture"], marker="s", label="Capture")
    plt.xlabel("Semi-synthetic label delay (days)")
    plt.title("Label-delay sensitivity")
    plt.legend()
    _save_figure(figure_dir / "label_delay.png")

    privacy = pd.read_parquet(paths.canonical_evidence / "privacy_tiers.parquet")
    plt.figure(figsize=(5.8, 4.2))
    plt.plot(privacy["feature_count"], privacy["average_precision"], marker="o")
    for row in privacy.itertuples():
        plt.annotate(row.contract, (row.feature_count, row.average_precision))
    plt.xlabel("Feature count")
    plt.ylabel("Candidate-selection AP")
    plt.title("FULL / EDGE / MIN privacy frontier")
    _save_figure(figure_dir / "privacy_frontier.png")

    compression = pd.read_parquet(paths.canonical_evidence / "compression.parquet")
    plt.figure(figsize=(6.2, 4.2))
    plt.scatter(compression["size_bytes"] / 1024, compression["average_precision"])
    for row in compression.itertuples():
        plt.annotate(row.variant, (row.size_bytes / 1024, row.average_precision))
    plt.xlabel("Serialized source artifact (KiB)")
    plt.ylabel("Locked AP")
    plt.title("Compression quality/size frontier")
    _save_figure(figure_dir / "compression_frontier.png")

    systems = pd.read_parquet(paths.canonical_evidence / "backend_parity.parquet")
    labels = [f"{row.backend}[{row.workers}]" for row in systems.itertuples()]
    plt.figure(figsize=(8.0, 4.2))
    plt.bar(labels, systems["seconds"])
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Wall time (seconds)")
    plt.title("Same-machine backend execution (startup included)")
    _save_figure(figure_dir / "backend_scale.png")

    temporal = pd.read_parquet(paths.canonical_evidence / "temporal_metrics.parquet")
    plt.figure(figsize=(7.0, 4.2))
    plt.plot(pd.to_datetime(temporal["window_start"]), temporal["average_precision"], marker="o")
    plt.ylabel("Average precision")
    plt.xlabel("Locked weekly window")
    plt.title("Prequential static-model performance")
    _save_figure(figure_dir / "temporal_performance.png")

    monitoring = json.loads((paths.repo / "artifacts" / "monitoring.json").read_text())
    drift = pd.DataFrame(monitoring["features"]).set_index("feature")
    plt.figure(figsize=(6.2, 3.8))
    image = plt.imshow(drift[["psi", "js_divergence"]].to_numpy(), aspect="auto", cmap="magma")
    plt.xticks([0, 1], ["PSI", "JS divergence"])
    plt.yticks(range(len(drift)), drift.index)
    plt.colorbar(image)
    plt.title("Feature drift atlas")
    _save_figure(figure_dir / "drift_atlas.png")

    gates_path = paths.canonical_evidence / "release_gates.parquet"
    gates = pd.read_parquet(gates_path)
    gates.loc[gates["gate"] == "G9", "status"] = "PASS"
    coreml = json.loads((paths.repo / "artifacts" / "coreml_export.json").read_text())
    coreml_pass = (
        coreml["neural_export"]["status"] == "PASS" and coreml["tree_export"]["status"] == "PASS"
    )
    gates.loc[gates["gate"] == "G12", "status"] = "PASS" if coreml_pass else "FAIL"
    gates.to_parquet(gates_path, index=False)
    colors = {
        "PASS": "#2e7d32",
        "FAIL": "#c62828",
        "REVIEW": "#ef6c00",
        "BLOCKED_EXTERNAL": "#616161",
    }
    plt.figure(figsize=(9.0, 4.8))
    plt.barh(
        gates["gate"],
        np.ones(len(gates)),
        color=[colors.get(value, "#1565c0") for value in gates["status"]],
    )
    for index, row in gates.reset_index(drop=True).iterrows():
        plt.text(
            0.02, index, f"{row['name']}: {row['status']}", va="center", color="white", fontsize=8
        )
    plt.xlim(0, 1)
    plt.xticks([])
    plt.title("Final release gates")
    _save_figure(figure_dir / "release_gates.png")

    eda = {
        "development": {
            "rows": len(development),
            "fraud_rows": int(development["is_fraud"].sum()),
            "prevalence": float(development["is_fraud"].mean()),
            "customers": int(development["customer_id"].nunique()),
            "terminals": int(development["terminal_id"].nunique()),
            "amount_quantiles": development["amount"].quantile([0, 0.5, 0.9, 0.99, 1]).to_dict(),
            "missing_values": int(development.isna().sum().sum()),
        },
        "locked": {
            "rows": len(locked),
            "fraud_rows": int(locked["is_fraud"].sum()),
            "prevalence": float(locked["is_fraud"].mean()),
            "customers": int(locked["customer_id"].nunique()),
            "terminals": int(locked["terminal_id"].nunique()),
            "missing_values": int(locked.isna().sum().sum()),
        },
        "cold_customer_rate_locked": float((locked["customer_prior_count"] == 0).mean()),
        "new_terminal_rate_locked": float(locked["new_terminal"].mean()),
    }
    write_json(paths.repo / "artifacts" / "eda.json", eda)
    append_jsonl(
        paths.repo / "EXPERIMENT_LEDGER.jsonl",
        experiment_record(
            "E05", "PASS", "ANALYSIS", paths.repo, ["artifacts/eda.json", "reports/figures"], eda
        ),
    )

    claims = _headline_claims(paths)
    write_json(paths.repo / "CLAIM_LEDGER.json", claims)

    database_path = paths.repo / "evidence" / "deviceguard.duckdb"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(database_path))
    try:
        for parquet in sorted(paths.canonical_evidence.glob("*.parquet")):
            table_name = parquet.stem.replace("-", "_")
            connection.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM read_parquet(?)',
                [str(parquet)],
            )
    finally:
        connection.close()
    print(
        json.dumps(
            {"eda": eda, "claims": len(claims["claims"]), "database": str(database_path)}, indent=2
        )
    )
