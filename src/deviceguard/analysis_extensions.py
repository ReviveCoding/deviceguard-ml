"""Post-locked capacity, slice, ablation, and explainability analyses."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Paths
from .features import EDGE_FEATURES, model_matrix
from .governance import append_jsonl, experiment_record, write_json
from .metrics import classification_metrics


def _cp_at_k(predictions: pd.DataFrame, score_column: str, k: int = 100) -> pd.DataFrame:
    data = predictions.copy()
    data["day"] = data["t_event"].dt.floor("D")
    customer_day = data.groupby(["day", "customer_id"], observed=True).agg(
        score=(score_column, "max"), fraud=("is_fraud", "max")
    )
    rows: list[dict[str, Any]] = []
    for day, group in customer_day.groupby(level="day", observed=True):
        ranked = group.nlargest(min(k, len(group)), "score")
        total_fraud_customers = int(group["fraud"].sum())
        captured = int(ranked["fraud"].sum())
        rows.append(
            {
                "day": day,
                "model": score_column.replace("_score", ""),
                "k": min(k, len(group)),
                "cp_at_k": float(ranked["fraud"].mean()),
                "fraud_customer_capture": (
                    captured / total_fraud_customers if total_fraud_customers else 0.0
                ),
                "fraud_customers": total_fraud_customers,
            }
        )
    return pd.DataFrame(rows)


def run_analysis_extensions(paths: Paths) -> None:
    locked = pd.read_parquet(paths.data / "curated" / "open_core_locked_final_features.parquet")
    predictions = pd.read_parquet(paths.canonical_evidence / "locked_predictions.parquet")
    y = locked["is_fraud"].to_numpy(dtype=np.int8)
    cp = pd.concat(
        [
            _cp_at_k(predictions, "xgboost_score"),
            _cp_at_k(predictions, "deviceguard_score"),
        ],
        ignore_index=True,
    )
    cp.to_parquet(paths.canonical_evidence / "review_capacity.parquet", index=False)

    slice_definitions = {
        "ALL": np.ones(len(locked), dtype=bool),
        "COLD_CUSTOMER": locked["customer_prior_count"].to_numpy() == 0,
        "RETURNING_CUSTOMER": locked["customer_prior_count"].to_numpy() > 0,
        "NEW_TERMINAL": locked["new_terminal"].to_numpy() == 1,
        "AMOUNT_TAIL_P99": locked["amount"].to_numpy() >= locked["amount"].quantile(0.99),
        "VELOCITY_ACTIVITY": locked["customer_velocity_1h"].to_numpy() > 0,
        "KNOWN_FRAUD_OR_LEGIT": ~locked["fraud_family"].str.startswith("NOVEL").to_numpy(),
    }
    slice_rows: list[dict[str, Any]] = []
    for name, mask in slice_definitions.items():
        if mask.sum() and len(np.unique(y[mask])) == 2:
            for model, score_column in (
                ("xgboost", "xgboost_score"),
                ("deviceguard", "deviceguard_score"),
            ):
                slice_rows.append(
                    {
                        "slice": name,
                        "model": model,
                        **classification_metrics(
                            y[mask], predictions.loc[mask, score_column].to_numpy()
                        ).to_dict(),
                    }
                )
    pd.DataFrame(slice_rows).to_parquet(
        paths.canonical_evidence / "slice_metrics.parquet", index=False
    )

    model = XGBClassifier()
    model.load_model(paths.models / "open_core_v21" / "xgboost_cuda.json")
    sample = locked.sample(n=min(10_000, len(locked)), random_state=20260907)
    sample_x = model_matrix(sample, EDGE_FEATURES)
    sample_y = sample["is_fraud"].to_numpy(dtype=np.int8)
    contributions = model.get_booster().predict(xgb.DMatrix(sample_x), pred_contribs=True)
    shap_values = np.mean(np.abs(contributions[:, :-1]), axis=0)
    permutation = permutation_importance(
        model,
        sample_x,
        sample_y,
        scoring="average_precision",
        n_repeats=3,
        random_state=20260907,
        n_jobs=1,
    )
    explanation = pd.DataFrame(
        {
            "feature": EDGE_FEATURES,
            "mean_abs_tree_shap": shap_values,
            "permutation_ap_decrease_mean": permutation.importances_mean,
            "permutation_ap_decrease_std": permutation.importances_std,
        }
    ).sort_values("mean_abs_tree_shap", ascending=False)
    explanation.to_parquet(paths.canonical_evidence / "explainability.parquet", index=False)
    reason_codes = {
        "amount": "UNUSUAL_AMOUNT",
        "log_amount": "UNUSUAL_AMOUNT",
        "amount_deviation": "UNUSUAL_AMOUNT",
        "customer_velocity_1h": "HIGH_VELOCITY",
        "customer_velocity_24h": "HIGH_VELOCITY",
        "new_terminal": "NEW_ENTITY",
        "terminal_prior_count": "ENTITY_NOVELTY",
        "customer_prior_count": "ENTITY_NOVELTY",
        "distance_from_home": "BEHAVIOR_SHIFT",
        "confirmed_fraud_rate": "BEHAVIOR_SHIFT",
        "fusion_disagreement": "MODEL_DISAGREEMENT",
    }
    evidence = {
        "tree_shap_scope": "offline associative attribution; not causal",
        "permutation_scope": "post-locked diagnostic; not model selection",
        "sample_rows": len(sample),
        "top_features": explanation.head(8).to_dict(orient="records"),
        "reason_codes": reason_codes,
        "cp_at_100_mean": cp.groupby("model", observed=True)["cp_at_k"].mean().to_dict(),
    }
    write_json(paths.repo / "artifacts" / "explainability.json", evidence)

    figure_dir = paths.repo / "reports" / "figures"
    top = explanation.head(10).sort_values("mean_abs_tree_shap")
    plt.figure(figsize=(7.0, 4.8))
    plt.barh(top["feature"], top["mean_abs_tree_shap"])
    plt.xlabel("Mean absolute TreeSHAP value")
    plt.title("Frozen XGBoost offline attribution")
    plt.tight_layout()
    plt.savefig(figure_dir / "tree_shap.png", dpi=180, bbox_inches="tight")
    plt.close()

    cp_summary = cp.groupby("model", observed=True)["cp_at_k"].mean()
    plt.figure(figsize=(5.2, 3.8))
    plt.bar(cp_summary.index, cp_summary.values)
    plt.ylabel("Mean daily CP@100")
    plt.title("Locked customer review capacity")
    plt.tight_layout()
    plt.savefig(figure_dir / "cp_at_100.png", dpi=180, bbox_inches="tight")
    plt.close()

    append_jsonl(
        paths.repo / "EXPERIMENT_LEDGER.jsonl",
        experiment_record(
            "E29-EXPLAINABILITY",
            "PASS",
            "ANALYSIS",
            paths.repo,
            [
                "artifacts/explainability.json",
                str(paths.canonical_evidence / "review_capacity.parquet"),
                str(paths.canonical_evidence / "slice_metrics.parquet"),
            ],
            evidence,
        ),
    )
    print(json.dumps(evidence, indent=2))
