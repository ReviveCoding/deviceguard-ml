#!/usr/bin/env python3
"""Generate read-only V7 operational diagnostics from sealed predictions."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")
sys.path.insert(0, str(REPO / "src"))

from deviceguard.v7.core import metrics  # noqa: E402
from deviceguard.v7_posthoc.core import stable_budget, supported_slice  # noqa: E402

LABEL = "DESCRIPTIVE_POSTHOC"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value.strip() + "\n")
    else:
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def slice_rows(
    name: str,
    values: np.ndarray,
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    for value in np.unique(values):
        mask = values == value
        for model, model_scores in scores.items():
            result = supported_slice(labels[mask], model_scores[mask], thresholds[model])
            rows.append(
                {
                    "slice_family": name,
                    "slice": str(value),
                    "model": model,
                    "supported": result is not None,
                    "metrics": result,
                }
            )
    return rows


def main() -> None:
    freeze = json.loads((REPO / "configs/v7_posthoc/POSTHOC_FREEZE.json").read_text())
    if sha256(REPO / "artifacts/v7/CANONICAL_RESULTS.json") != freeze["canonical_results_sha256"]:
        raise RuntimeError("canonical result changed after post-hoc freeze")
    canonical = json.loads((REPO / "artifacts/v7/CANONICAL_RESULTS.json").read_text())
    role_file = np.load(RUNTIME / "data/validated/v5/role_indices.npz")
    locked = role_file["LOCKED_FUTURE_V5"]
    x = np.load(RUNTIME / "data/curated/v5/ieee_edge_float32.npy", mmap_mode="r")
    labels_all = np.load(RUNTIME / "data/curated/v5/labels.npy", mmap_mode="r")
    times_all = np.load(RUNTIME / "data/curated/v5/transaction_dt.npy", mmap_mode="r")
    labels = np.asarray(labels_all[locked], dtype=np.int8)
    features = np.asarray(x[locked], dtype=np.float64)
    times = np.asarray(times_all[locked], dtype=np.float64)
    scores_file = np.load(RUNTIME / "runs/v7/canonical_scores/v7_calibrated_scores.npz")
    scores = {
        "v7_compact_calibrated": np.asarray(scores_file["compact_calibrated"], dtype=np.float64),
        "v7_xgboost_compatible": np.asarray(scores_file["xgboost_calibrated"], dtype=np.float64),
    }
    thresholds = {
        "v7_compact_calibrated": canonical["thresholds"]["v7_compact_calibrated"],
        "v7_xgboost_compatible": canonical["thresholds"]["v7_xgboost_coreml_compat_calibrated"],
    }
    diagnostics = []
    time_bin = np.digitize(times, np.quantile(times, [0.25, 0.5, 0.75]))
    amount_bin = np.digitize(features[:, 0], np.quantile(features[:, 0], [0.25, 0.5, 0.75]))
    missing_bin = np.sum(~np.isfinite(features), axis=1)
    diagnostics.extend(slice_rows("temporal_quartile", time_bin, labels, scores, thresholds))
    diagnostics.extend(slice_rows("amount_quartile", amount_bin, labels, scores, thresholds))
    diagnostics.extend(slice_rows("ProductCD_encoded", features[:, 1], labels, scores, thresholds))
    diagnostics.extend(slice_rows("missing_count", missing_bin, labels, scores, thresholds))
    for index, name in ((8, "addr1"), (9, "addr2"), (10, "dist1"), (11, "dist2")):
        state = np.where(np.isfinite(features[:, index]), "present", "missing")
        diagnostics.extend(slice_rows(name, state, labels, scores, thresholds))

    compact = scores["v7_compact_calibrated"]
    portable = scores["v7_xgboost_compatible"]
    compact_decision = compact >= thresholds["v7_compact_calibrated"]
    portable_decision = portable >= thresholds["v7_xgboost_compatible"]
    fraud = labels == 1
    legitimate = ~fraud
    disagreement = {
        "label": LABEL,
        "pearson_score_correlation": float(np.corrcoef(compact, portable)[0, 1]),
        "spearman_score_correlation": float(spearmanr(compact, portable).statistic),
        "decision_overlap": int((compact_decision & portable_decision).sum()),
        "compact_only": int((compact_decision & ~portable_decision).sum()),
        "xgboost_only": int((portable_decision & ~compact_decision).sum()),
        "neither": int((~portable_decision & ~compact_decision).sum()),
        "compact_unique_false_positive": int(
            (compact_decision & ~portable_decision & legitimate).sum()
        ),
        "xgboost_unique_false_positive": int(
            (portable_decision & ~compact_decision & legitimate).sum()
        ),
        "compact_unique_false_negative": int((~compact_decision & portable_decision & fraud).sum()),
        "xgboost_unique_false_negative": int((~portable_decision & compact_decision & fraud).sum()),
    }

    v5 = np.load(RUNTIME / "runs/v5/locked_predictions/catboost_edge.npz")
    v6 = np.asarray(
        np.load(RUNTIME / "runs/v6/locked_scores/compact_mlp_distilled__LOCKED_FUTURE_V5.npy"),
        dtype=np.float64,
    )
    generations = {
        "v5_catboost": np.asarray(v5["calibrated_score"], dtype=np.float64),
        "v6_compact_raw": v6,
        **scores,
    }
    cross_generation = []
    for model, model_scores in generations.items():
        decision = stable_budget(model_scores)
        threshold = float(np.min(model_scores[decision]))
        cross_generation.append(
            {
                "model": model,
                "label": "DESCRIPTIVE_CROSS_GENERATION_POSTHOC",
                **metrics(labels, model_scores, threshold),
            }
        )

    privacy = json.loads((REPO / "artifacts/v7/PRIVACY_UTILITY_FRONTIER.json").read_text())
    joint = json.loads((REPO / "evidence/v7/DP_SECAGG_JOINT.json").read_text())
    external = json.loads((REPO / "external_validation/v7/EXTERNAL_VALIDATION.json").read_text())
    output = {
        "status": "PASS_DESCRIPTIVE_POSTHOC",
        "canonical_predictions_regenerated": False,
        "model_retrained": False,
        "recalibrated": False,
        "calibration_slices": diagnostics,
        "disagreement": disagreement,
        "privacy_utility": {
            "label": "OPERATIONAL_WHAT_IF",
            "rows": privacy["rows"],
            "portfolio": privacy["portfolio"],
        },
        "secagg": {"label": "OPERATIONAL_WHAT_IF", **joint},
        "external": {
            "label": LABEL,
            "dataset": external["dataset"],
            "models": external["models"],
        },
        "cross_generation": cross_generation,
    }
    artifact = REPO / "artifacts/v7_posthoc/OPERATIONAL_DIAGNOSTICS.json"
    write(artifact, output)

    supported = [row for row in diagnostics if row["supported"]]
    write(
        REPO / "reports/v7_posthoc/OPERATIONAL_DIAGNOSTICS.md",
        f"""
# V7 operational diagnostics

All results are `DESCRIPTIVE_POSTHOC`; privacy/SecAgg scenarios are
`OPERATIONAL_WHAT_IF`. No model was retrained, recalibrated, or rescored.

- Supported calibration slices: {len(supported)} of {len(diagnostics)} model-slices.
- Pearson/Spearman score correlation: {disagreement["pearson_score_correlation"]:.6f} /
  {disagreement["spearman_score_correlation"]:.6f}.
- Decision overlap: {disagreement["decision_overlap"]}; compact-only:
  {disagreement["compact_only"]}; XGBoost-only: {disagreement["xgboost_only"]}.
- Privacy frontier and matched SecAgg wall overhead are copied byte-semantically from
  canonical evidence; no new privacy selection is made.
- External diagnostics remain separate `EXTERNAL_PUBLIC_METHOD_VALIDATION` evidence.
""",
    )
    write(
        REPO / "reports/v7_posthoc/CROSS_GENERATION.md",
        "# Cross-generation comparison\n\nEvery row is "
        "`DESCRIPTIVE_CROSS_GENERATION_POSTHOC`; no causal improvement claim is made.\n\n"
        + "\n".join(
            f"- {row['model']}: AP {row['average_precision']:.6f}, Brier "
            f"{row['brier']:.6f}, ECE {row['ece']:.6f}."
            for row in cross_generation
        ),
    )
    write(
        REPO / "reports/v7_posthoc/PRIVACY_SECAGG_DIAGNOSTICS.md",
        """
# Privacy and SecAgg diagnostics

Label: `OPERATIONAL_WHAT_IF`.

Epsilon, utility, convergence, client dispersion, communication lower bounds, and runtime
are read directly from canonical runs. SecAgg overhead is a wall-clock comparison;
protocol/share byte overhead remains unavailable. SecAgg supplies no epsilon. Joint-run
epsilon is identical to DP-only because the same Gaussian event ledger is used.
""",
    )
    write(
        REPO / "reports/v7_posthoc/EXTERNAL_DIAGNOSTICS.md",
        """
# External-validation diagnostics

Label: `DESCRIPTIVE_POSTHOC` over the sealed `EXTERNAL_PUBLIC_METHOD_VALIDATION` result.
Aggregate calibration, false positives, false negatives, and model ranking are displayed
without direct-transfer or IEEE feature-semantic claims. No external model was retrained.
""",
    )
    print(json.dumps({"status": output["status"], "supported_slices": len(supported)}, indent=2))


if __name__ == "__main__":
    main()
