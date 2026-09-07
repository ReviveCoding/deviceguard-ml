"""Canonical v4 figures, reports, claim ledger, and final status."""

# Report prose is kept as readable Markdown source rather than mechanically wrapped.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from .config import Paths
from .governance import sha256_file, utc_now, write_json
from .v4_data import ROLE_NAMES


def _short(name: str) -> str:
    replacements = {
        "R0_RULES_IEEE_MIN": "Rules (MIN)",
        "B1_LOGISTIC_IEEE_MIN": "Logistic (MIN)",
        "B2_XGBOOST_CUDA_IEEE_FULL": "XGBoost (FULL)",
        "B3_CATBOOST_GPU_IEEE_FULL": "CatBoost (FULL)",
        "M6_TABM_IEEE_EDGE": "TabM (EDGE)",
        "M7_TABM_MINI_IEEE_EDGE": "TabM-mini (EDGE)",
        "M8_FT_TRANSFORMER_IEEE_EDGE": "FT-Transformer (EDGE)",
    }
    return replacements.get(name, name)


def _load(paths: Paths) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    qa = json.loads((paths.repo / "artifacts/v4/IEEE_CIS_DATA_QA.json").read_text())
    locked = json.loads((paths.repo / "artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json").read_text())
    resources = json.loads((paths.repo / "artifacts/v4/MODEL_RESOURCE_EVIDENCE.json").read_text())
    tabpfn = json.loads((paths.repo / "artifacts/v4/TABPFN_RESULT.json").read_text())
    return qa, locked, resources, tabpfn


def _save(fig: Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_figures(
    paths: Paths, qa: dict[str, Any], locked: dict[str, Any], resources: dict[str, Any]
) -> list[str]:
    root = paths.repo / "reports/v4/figures"
    root.mkdir(parents=True, exist_ok=True)
    labels = np.load(paths.data / "curated/v4/labels.npy")
    dt = np.load(paths.data / "curated/v4/transaction_dt.npy")
    locked_indices = np.load(
        locked["results"][locked["best_external_model"]]["prediction_artifact"]
    )["transaction_id"]
    locked_labels = labels[locked_indices]
    outputs: list[Path] = []

    order = np.argsort(dt, kind="stable")
    bins = np.array_split(order, 50)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        [float(dt[index].mean()) for index in bins], [float(labels[index].mean()) for index in bins]
    )
    ax.set(
        title="IEEE-CIS fraud prevalence through TransactionDT",
        xlabel="TransactionDT",
        ylabel="Fraud prevalence",
    )
    outputs.append(root / "fraud_prevalence_transactiondt.png")
    _save(fig, outputs[-1])

    profiles: list[tuple[str, float]] = []
    for section, rows in (
        ("transaction", qa["transaction_columns"]),
        ("identity", qa["identity_columns"]),
    ):
        total = qa["transaction_rows"] if section == "transaction" else qa["identity_rows"]
        profiles.extend(
            (f"{section}:{row['column']}", row["missing_count"] / total) for row in rows
        )
    top = sorted(profiles, key=lambda item: item[1], reverse=True)[:30]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([name for name, _ in top][::-1], [value for _, value in top][::-1])
    ax.set(title="Top IEEE-CIS source-column missingness", xlabel="Missing fraction")
    outputs.append(root / "missingness.png")
    _save(fig, outputs[-1])

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(ROLE_NAMES, [qa["role_summary"][name]["row_count"] for name in ROLE_NAMES])
    ax.tick_params(axis="x", rotation=25)
    ax.set(title="Frozen chronological role sizes", ylabel="Rows")
    outputs.append(root / "temporal_roles.png")
    _save(fig, outputs[-1])

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in locked["ranking_by_average_precision"]:
        scores = np.load(locked["results"][name]["prediction_artifact"])["calibrated_score"]
        precision, recall, _ = precision_recall_curve(locked_labels, scores)
        ax.plot(recall, precision, label=_short(name))
    ax.set(
        title="LOCKED_FUTURE precision-recall curves",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(fontsize=7)
    outputs.append(root / "pr_curves.png")
    _save(fig, outputs[-1])

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in locked["ranking_by_average_precision"]:
        rows = locked["results"][name]["matched_friction"]
        points = [rows[key] for key in sorted(rows, key=float)]
        ax.plot(
            [row["legitimate_friction"] for row in points],
            [row["fraud_capture"] for row in points],
            marker="o",
            label=_short(name),
        )
    ax.set(
        title="Matched-friction frontier",
        xlabel="Observed legitimate friction",
        ylabel="Fraud capture",
    )
    ax.legend(fontsize=7)
    outputs.append(root / "matched_friction_frontier.png")
    _save(fig, outputs[-1])

    ordered = locked["ranking_by_average_precision"][::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [_short(name) for name in ordered],
        [locked["results"][name]["metrics"]["average_precision"] for name in ordered],
    )
    ax.set(title="LOCKED_FUTURE average precision", xlabel="Average precision")
    outputs.append(root / "average_precision_comparison.png")
    _save(fig, outputs[-1])

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in locked["ranking_by_average_precision"]:
        row = resources[name]
        ax.scatter(
            row["artifact_size_bytes"] / 1024**2,
            locked["results"][name]["metrics"]["average_precision"],
            s=55,
        )
        ax.annotate(
            _short(name),
            (
                row["artifact_size_bytes"] / 1024**2,
                locked["results"][name]["metrics"]["average_precision"],
            ),
            fontsize=7,
        )
    ax.set_xscale("symlog", linthresh=0.001)
    ax.set(
        title="Model resource Pareto",
        xlabel="Artifact size (MiB, symlog)",
        ylabel="Average precision",
    )
    outputs.append(root / "resource_pareto.png")
    _save(fig, outputs[-1])

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in locked["ranking_by_average_precision"][:4]:
        scores = np.load(locked["results"][name]["prediction_artifact"])["calibrated_score"]
        observed, predicted = calibration_curve(
            locked_labels, scores, n_bins=12, strategy="quantile"
        )
        ax.plot(predicted, observed, marker="o", label=_short(name))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    ax.set(
        title="LOCKED_FUTURE calibration",
        xlabel="Mean predicted probability",
        ylabel="Observed fraud rate",
    )
    ax.legend(fontsize=7)
    outputs.append(root / "calibration.png")
    _save(fig, outputs[-1])

    fig, ax = plt.subplots(figsize=(8, 5))
    for name in locked["ranking_by_average_precision"][:4]:
        slices = locked["results"][name]["temporal_slices"]
        ax.plot(
            [row["slice"] for row in slices],
            [row["average_precision"] for row in slices],
            marker="o",
            label=_short(name),
        )
    ax.set(
        title="LOCKED_FUTURE time-slice stability",
        xlabel="Chronological slice",
        ylabel="Average precision",
    )
    ax.legend(fontsize=7)
    outputs.append(root / "time_slice_stability.png")
    _save(fig, outputs[-1])

    v2 = json.loads((paths.repo / "artifacts/v2/final_v2_results.json").read_text())
    v2_gaps = {row["candidate"]: row["ap_estimate"] for row in v2["bootstrap"]}
    v4_gaps = {
        name: stats["average_precision_difference"]["estimate"]
        for name, stats in locked["paired_block_statistics"].items()
        if not name.startswith(("R0_", "B1_"))
    }
    names = [f"v2:{name}" for name in v2_gaps] + [f"v4:{_short(name)}" for name in v4_gaps]
    values = list(v2_gaps.values()) + list(v4_gaps.values())
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(names, values)
    ax.axvline(0, color="black", linewidth=1)
    ax.set(
        title="Direction versus XGBoost by evidence class", xlabel="Average-precision difference"
    )
    outputs.append(root / "open_core_vs_ieee_direction.png")
    _save(fig, outputs[-1])
    return [str(path.relative_to(paths.repo)) for path in outputs]


def _metric_table(locked: dict[str, Any]) -> str:
    lines = [
        "| Model | Contract | AP | Recall@1%FPR | Capture@1% policy | Observed friction | Calibrator |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name in locked["ranking_by_average_precision"]:
        row = locked["results"][name]
        metrics = row["metrics"]
        policy = row["matched_friction"]["0.01"]
        lines.append(
            f"| {_short(name)} | {row['contract']} | {metrics['average_precision']:.4f} | "
            f"{metrics['recall_at_fpr_1pct']:.4f} | {policy['fraud_capture']:.4f} | "
            f"{policy['legitimate_friction']:.4%} | {row['calibrator']} |"
        )
    return "\n".join(lines)


def create_reports(paths: Paths) -> dict[str, Any]:
    qa, locked, resources, tabpfn = _load(paths)
    report_root = paths.repo / "reports/v4"
    report_root.mkdir(parents=True, exist_ok=True)
    figures = create_figures(paths, qa, locked, resources)
    table = _metric_table(locked)
    best = locked["results"][locked["best_external_model"]]
    best_policy = best["matched_friction"]["0.01"]
    xgb_cat = locked["paired_block_statistics"]["B3_CATBOOST_GPU_IEEE_FULL"]
    ap_interval = xgb_cat["average_precision_difference"]

    data_card = f"""# IEEE-CIS Data Card

Evidence class: `V4_IEEE_CIS_PUBLIC_EXTERNAL`. This is the public Kaggle IEEE-CIS Fraud Detection benchmark, not Apple, Wallet, production, or prospective deployment data.

- Qualified transactions: {qa["transaction_rows"]:,}; identities: {qa["identity_rows"]:,}.
- Fraud prevalence: {qa["fraud_prevalence"]:.4%}.
- Identity join coverage: {qa["identity_join_fraction"]:.4%}.
- TransactionID uniqueness passed in both source tables; core duplicate counts are zero.
- TransactionDT range: {qa["transaction_dt_min"]:,}-{qa["transaction_dt_max"]:,}.
- `isFraud` domain is exactly {{0, 1}}.
- Source hashes, sizes, schemas, schema fingerprints, and access boundary are in `artifacts/v4/IEEE_CIS_SOURCE_MANIFEST.json`.
- Full column missingness and cardinality are in `artifacts/v4/IEEE_CIS_DATA_QA.json`.
- Raw CSV/ZIP files remain outside Git. Kaggle public test data were not used as labeled evidence.

## Temporal roles

| Role | Rows | TransactionDT min | TransactionDT max | Fraud prevalence |
|---|---:|---:|---:|---:|
"""
    for role in ROLE_NAMES:
        row = qa["role_summary"][role]
        data_card += f"| {role} | {row['row_count']:,} | {row['transaction_dt_min']:,} | {row['transaction_dt_max']:,} | {row['fraud_prevalence']:.4%} |\n"
    data_card += """

## Feature contracts

`IEEE_FULL` contains permitted benchmark predictors after identifier, label, and time exclusion. `IEEE_EDGE` contains 14 publicly named transaction attributes with plausible transaction-time semantics. `IEEE_MIN` contains TransactionAmt, ProductCD, card4, and card6. Anonymous C/D/M/V fields and identity fields are FULL-only; no anonymous variable is described as a physical device signal. All encoding and imputation parameters were learned from FIT only.

Feature masking provides no formal privacy guarantee. No IEEE-CIS differential-privacy claim is made.
"""
    (report_root / "IEEE_CIS_DATA_CARD.md").write_text(data_card)

    ieee = f"""# IEEE-CIS Results

Protocol: `{locked["protocol_id"]}`. Freeze B SHA-256: `{locked["freeze_b_sha256"]}`. The first readout attempt was preserved after a systems-timing dependency defect; r2 performed a fresh, separate locked readout without changing scientific bundles.

{table}

The external decision is **{locked["external_decision"]}**. XGBoost is best with AP {best["metrics"]["average_precision"]:.4f}, Recall@1%FPR {best["metrics"]["recall_at_fpr_1pct"]:.4f}, and fraud capture {best_policy["fraud_capture"]:.4f} at observed locked legitimate friction {best_policy["legitimate_friction"]:.4%}. Thresholds were model-specific and learned on POLICY, so temporal drift can move locked friction away from exactly 1%.

CatBoost minus XGBoost AP is {ap_interval["estimate"]:.4f}, with a 95% paired contiguous-time-block interval [{ap_interval["ci_low"]:.4f}, {ap_interval["ci_high"]:.4f}]. This establishes XGBoost's advantage under the prespecified rule. The result does not establish Apple production impact or device latency.

Prediction arrays remain under the runtime root. Every result record binds its role, input hash, freeze hash, and prediction SHA-256. In prediction NPZ files, the legacy key `transaction_id` contains the zero-based qualified source-row index used for deterministic label alignment; it is not the IEEE TransactionID value.
"""
    (report_root / "IEEE_CIS_RESULTS.md").write_text(ieee)

    tab_report = f"""# TabPFN-3 Results

Status: **{tabpfn["status"]}**. Evaluated: `{str(tabpfn["evaluated"]).lower()}`.

Official `tabpfn` {tabpfn["package_version"]} was installed only in `envs/tabpfn-v4`. The cached Prior Labs API token passed validity checking, but the official API returned `weight_license_accepted=False` for TabPFN-3. Consequently no checkpoint was downloaded and no IEEE prediction or metric was generated.

The pre-outcome handoff freezes the supported 14-feature IEEE_EDGE contract, all development roles, an unlabeled LOCKED_FUTURE matrix, environment hash, intended CUDA/low-memory configuration, and `ignore_pretraining_limits=False`. Installed documentation says TabPFN-3 supports envelopes including 1,000,000x200; IEEE_FULL at 432 features and 295k FIT rows was not forced through. The weights are documented as non-commercial, so commercial deployability is not established even if access is later accepted.
"""
    (report_root / "TABPFN3_RESULTS.md").write_text(tab_report)

    comparison = f"""# External Model Comparison

{table}

XGBoost is the anchor and winner. CatBoost has slightly higher ROC-AUC but materially lower AP and matched-friction capture; the paired AP interval excludes zero against CatBoost. Modern neural models did not become competitive with FULL tree ensembles in this protocol. FT-Transformer is the strongest EDGE model, but architecture and feature contract are confounded, so this is not a pure feature-ablation claim. TabPFN is excluded from the numeric ranking because official weight-license acceptance failed.
"""
    (report_root / "EXTERNAL_MODEL_COMPARISON.md").write_text(comparison)

    synthesis = """# Open-Core / External Synthesis

Evidence classes remain separate; no metrics are averaged across them.

- `V1_OPEN_CORE_SIMULATED`: decision remains BLOCK_DEPLOYMENT.
- `V2_ADVANCED_OPEN_CORE_SIMULATED`: RETAIN_XGBOOST.
- `V2_DISTILLATION_SUPPLEMENT_SIMULATED`: same-seed EDGE distillation AP difference +0.0244, secondary evidence only.
- `V4_IEEE_CIS_PUBLIC_EXTERNAL`: CONFIRM_XGBOOST.
- `V4_TABPFN_PUBLIC_EXTERNAL`: not evaluated because the TabPFN-3 weight license was not accepted.
- `APPLE_DEVICE_RUNTIME`: BLOCKED_EXTERNAL.

IEEE-CIS confirms the direction of the v2 XGBoost conclusion. The tested neural models remain well behind realistic FULL tree ensembles. FULL models outperform the EDGE candidates here, although model and contract differ and anonymous features have no asserted device semantics. The simulated distillation improvement motivates a future public-data edge-transfer experiment; it is not itself public external validation.
"""
    (report_root / "OPEN_CORE_EXTERNAL_SYNTHESIS.md").write_text(synthesis)

    resource_lines = [
        "# Model Resource Pareto",
        "",
        "| Model | Fit seconds | Peak VRAM | Artifact MiB | Inference rows/s | Path qualification |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in locked["ranking_by_average_precision"]:
        row = resources[name]
        peak = (
            "n/a"
            if row["peak_vram_bytes"] is None
            else f"{row['peak_vram_bytes'] / 1024**3:.2f} GiB"
        )
        resource_lines.append(
            f"| {_short(name)} | {row['fit_seconds']:.2f} | {peak} | {row['artifact_size_bytes'] / 1024**2:.3f} | {row['inference_rows_per_second']:.0f} | {row['inference_path']} |"
        )
    resource_lines.extend(
        [
            "",
            "XGBoost timing includes DMatrix transfer and is not native CUDA-resident throughput because CuPy was absent. CatBoost prediction-device locality was not verified. PyTorch neural timings are CUDA timings. These Linux measurements are not Apple-device latency.",
        ]
    )
    (report_root / "MODEL_RESOURCE_PARETO.md").write_text("\n".join(resource_lines) + "\n")

    decision = f"""# Final Portfolio Decision

The v4 external decision is **{locked["external_decision"]}**. Retain **XGBoost IEEE_FULL** as the best external/offline candidate and **FT-Transformer IEEE_EDGE** as the best measured edge-oriented candidate for research comparison. This does not approve deployment: IEEE-CIS is a public benchmark, EDGE semantics are conservative rather than hardware-proven, and no Apple runtime was measured.

Existing v1/v2 structural Core ML evidence remains intact. No v4 export was scientifically necessary because the external winner is still XGBoost and conversion should not dictate model selection. Core ML execution and physical Mac/iPhone latency remain `BLOCKED_EXTERNAL`.

TabPFN-3 remains a non-commercial, unevaluated foundation-model baseline pending explicit weight-license acceptance. GitHub push remains `BLOCKED_USER_ACTION` because no origin exists.
"""
    (report_root / "FINAL_PORTFOLIO_DECISION.md").write_text(decision)

    bullets = f"""# Resume-Safe Final Bullets

- Built a leakage-controlled, chronological IEEE-CIS fraud benchmark over {qa["transaction_rows"]:,} public transactions with two pre-readout freezes, FIT-only preprocessing, model-specific calibration, and paired time-block inference.
- Achieved locked public-benchmark AP {best["metrics"]["average_precision"]:.3f} and {best_policy["fraud_capture"]:.1%} fraud capture at {best_policy["legitimate_friction"]:.2%} observed legitimate friction with CUDA XGBoost; every number is bound to a prediction hash and freeze.
- Benchmarked CUDA XGBoost, GPU CatBoost, TabM, TabM-mini, FT-Transformer, logistic, and rules; XGBoost significantly exceeded CatBoost by {abs(ap_interval["estimate"]):.3f} AP (paired 95% interval for CatBoost-XGBoost {ap_interval["ci_low"]:.3f} to {ap_interval["ci_high"]:.3f}).
- Preserved simulated open-core distillation as secondary research evidence and kept public external, simulated, privacy, Core ML structural, and physical-device evidence classes separate.
"""
    (report_root / "RESUME_BULLETS_FINAL.md").write_text(bullets)

    interview = f"""# Interview Brief

DeviceGuard-ML v4 answers whether the earlier simulated XGBoost conclusion survives a public, realistic fraud benchmark. I qualified Kaggle access and source bytes, converted the 590,540-row wide CSVs to streaming Parquet, created six strict chronological roles, and froze inputs and methodology before tuning. After bounded GPU searches, I froze model artifacts, per-model calibrators, and friction thresholds before opening LOCKED_FUTURE.

XGBoost led with AP {best["metrics"]["average_precision"]:.4f} and capture {best_policy["fraud_capture"]:.4f}; the CatBoost-XGBoost AP interval [{ap_interval["ci_low"]:.4f}, {ap_interval["ci_high"]:.4f}] supported the decision. A failed first systems-timing attempt was preserved and superseded instead of being silently repaired. The modern neural EDGE models were negative results, and TabPFN was blocked because its valid API token had not accepted the non-commercial v3 weight license.

The key boundary is evidence discipline: IEEE-CIS is public benchmark evidence, not Apple data; anonymous variables are not called device signals; structural Core ML conversion is not runtime; and no privacy guarantee is inferred from masked fields.
"""
    (report_root / "INTERVIEW_BRIEF_FINAL.md").write_text(interview)

    claim_ledger = {
        "protocol_id": locked["protocol_id"],
        "created_at": utc_now(),
        "claims": [
            {
                "evidence_class": "V1_OPEN_CORE_SIMULATED",
                "claim": "v1 decision BLOCK_DEPLOYMENT",
                "source": "FINAL_STATUS.md",
                "status": "SUPPORTED",
            },
            {
                "evidence_class": "V2_ADVANCED_OPEN_CORE_SIMULATED",
                "claim": "v2 decision RETAIN_XGBOOST",
                "source": "artifacts/v2/final_v2_results.json",
                "status": "SUPPORTED",
            },
            {
                "evidence_class": "V2_DISTILLATION_SUPPLEMENT_SIMULATED",
                "claim": "same-seed distillation AP difference +0.0244",
                "source": "artifacts/v2/distillation_paired_result.json",
                "status": "SUPPORTED_SECONDARY",
            },
            {
                "evidence_class": "V4_IEEE_CIS_PUBLIC_EXTERNAL",
                "claim": f"XGBoost locked AP {best['metrics']['average_precision']:.6f}",
                "source": "artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json",
                "prediction_sha256": best["prediction_sha256"],
                "status": "SUPPORTED",
            },
            {
                "evidence_class": "V4_TABPFN_PUBLIC_EXTERNAL",
                "claim": "TabPFN-3 performance",
                "source": "artifacts/v4/TABPFN_RESULT.json",
                "status": "UNSUPPORTED_BLOCKED_LICENSE",
            },
            {
                "evidence_class": "APPLE_DEVICE_RUNTIME",
                "claim": "physical Apple latency",
                "source": "reports/v4/FINAL_PORTFOLIO_DECISION.md",
                "status": "UNSUPPORTED_BLOCKED_EXTERNAL",
            },
        ],
        "forbidden": [
            "cross-class averaging",
            "Apple production impact",
            "IEEE-CIS DP",
            "anonymous features as physical signals",
            "Core ML conversion as runtime",
        ],
    }
    write_json(paths.repo / "evidence/v4/CLAIM_LEDGER_V4.json", claim_ledger)

    status = f"""# DeviceGuard-ML v4 Final Status

- v1 decision: `BLOCK_DEPLOYMENT` (`v1-open-core-locked`).
- v2 decision: `RETAIN_XGBOOST` (`v2-advanced-locked`).
- v3 decision: `BLOCK_EXTERNAL` (`v3-external-closure-partial`).
- v4 external decision: `{locked["external_decision"]}`.
- Best external model: `{locked["best_external_model"]}`.
- Best edge model: `{locked["best_edge_model"]}`.
- IEEE-CIS: AP {best["metrics"]["average_precision"]:.4f}; Recall@1%FPR {best["metrics"]["recall_at_fpr_1pct"]:.4f}; capture {best_policy["fraud_capture"]:.4f} at {best_policy["legitimate_friction"]:.4%} observed legitimate friction.
- TabPFN-3: `{tabpfn["status"]}`; no checkpoint, prediction, or metric.
- Core ML: existing structural evidence preserved; no v4 conversion required.
- Apple runtime: `BLOCKED_EXTERNAL`.
- GitHub push: `BLOCKED_USER_ACTION` (no origin).

Software qualification and final commit/tag are populated after all gates complete. This status makes no Apple-data, production-impact, physical-device-latency, or IEEE-CIS privacy claim.
"""
    (paths.repo / "FINAL_STATUS_V4.md").write_text(status)
    inventory = {relative: sha256_file(paths.repo / relative) for relative in figures}
    for name in [
        "IEEE_CIS_RESULTS.md",
        "IEEE_CIS_DATA_CARD.md",
        "TABPFN3_RESULTS.md",
        "EXTERNAL_MODEL_COMPARISON.md",
        "OPEN_CORE_EXTERNAL_SYNTHESIS.md",
        "MODEL_RESOURCE_PARETO.md",
        "FINAL_PORTFOLIO_DECISION.md",
        "RESUME_BULLETS_FINAL.md",
        "INTERVIEW_BRIEF_FINAL.md",
    ]:
        relative = f"reports/v4/{name}"
        inventory[relative] = sha256_file(paths.repo / relative)
    result = {"protocol_id": locked["protocol_id"], "created_at": utc_now(), "files": inventory}
    write_json(paths.repo / "artifacts/v4/REPORT_INVENTORY_V4.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", required=True)
    parser.parse_args()
    os.environ.setdefault("DEVICEGUARD_REPO", str(Path.cwd()))
    result = create_reports(Paths.from_environment())
    print(json.dumps({"report_count": len(result["files"])}))


if __name__ == "__main__":
    main()
