"""Render the incremental V5 post-hoc audit from sealed and validated artifacts."""

# ruff: noqa: E501, RUF001

from __future__ import annotations

import argparse
import json
from typing import Any

from v5_posthoc_slicing_audit import OUT, REPO, build

REPORTS = REPO / "reports/v5_posthoc"
BANNER = (
    "**POSTHOC_DIAGNOSTIC**. Sealed controlled EDGE decision: "
    "`INCONCLUSIVE_EDGE`. Sealed distillation decision: "
    "`INCONCLUSIVE_DISTILLATION`. No model selection, threshold, or model artifact changed.\n\n"
)


def table(headers: list[str], records: list[list[Any]]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(str(value) for value in record) + " |" for record in records),
        ]
    )


def f6(value: float | None) -> str:
    return "—" if value is None else f"{value:.6f}"


def percent(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def title(name: str) -> str:
    return f"# {name}\n\n{BANNER}"


def prose_reconciliation(canonical: dict[str, Any], aggregate: dict[str, Any]) -> dict[str, Any]:
    technical = (REPO / "reports/v5/FINAL_TECHNICAL_REPORT.md").read_text()
    final = (REPO / "FINAL_STATUS_V5.md").read_text()
    handoff = (REPO / "reports/v5/REPRODUCIBILITY_HANDOFF.md").read_text()
    bullets = (REPO / "reports/v5/RESUME_SAFE_BULLETS.md").read_text()
    readme = (REPO / "README.md").read_text()
    operations = (REPO / "reports/v5_posthoc/EXECUTIVE_SUMMARY.md").read_text()
    checks: dict[str, bool] = {}
    for rank, row in enumerate(
        sorted(canonical["models"][:7], key=lambda item: -item["metrics"]["average_precision"]), 1
    ):
        m = row["metrics"]
        p = row["frozen_policy_by_legitimate_friction_budget"]["0.01"]
        display = (
            f"| {rank} | {row['model']} | {row['calibrator']} | "
            f"{f6(m['average_precision'])} | {f6(m['recall_at_fpr_1pct'])} | "
            f"{f6(p['fraud_capture'])} | {f6(p['legitimate_friction'])} | "
            f"{f6(m['brier'])} | {f6(m['ece'])} |"
        )
        checks[f"technical_table_{row['model']}"] = display in technical
    difference = canonical["leader_vs_runner_up"]["average_precision_difference"]
    checks["final_status_freeze_hash"] = canonical["freeze_b_sha256"] in final
    checks["final_status_catboost_ap"] = (
        f6(canonical["models"][2]["metrics"]["average_precision"]) in final
    )
    checks["final_status_interval"] = all(
        f6(difference[key]) in final for key in ("ci_low", "ci_high")
    )
    checks["handoff_freeze_hash"] = canonical["freeze_b_sha256"] in handoff
    checks["technical_distillation_numbers"] = all(
        f6(canonical["distillation"]["statistics"]["average_precision_difference"][key])
        in technical
        for key in ("estimate", "ci_low", "ci_high")
    )
    checks["technical_full_edge_gap"] = (
        f6(
            canonical["full_vs_edge_information_gap"][
                "descriptive_average_precision_gap_full_v4_minus_best_edge_v5"
            ]
        )
        in technical
    )
    checks["technical_full_reference_ap"] = (
        f6(canonical["full_vs_edge_information_gap"]["metrics"]["average_precision"]) in technical
    )
    tab_comparison = canonical["tabpfn_foundation_baseline"]["comparison_vs_xgboost_edge"]
    for metric in ("average_precision_difference", "capture_at_1pct_difference"):
        checks[f"technical_tabpfn_vs_xgboost_{metric}"] = all(
            f6(tab_comparison[metric][key]) in technical
            for key in ("estimate", "ci_low", "ci_high")
        )
    by_name = {row["model"]: row for row in canonical["models"]}
    checks["technical_distillation_student_aps"] = all(
        f6(by_name[name]["metrics"]["average_precision"]) in technical
        for name in ("tabm_mini_edge_plain", "tabm_mini_edge_distilled")
    )
    temporal_aps = [
        item["average_precision"]
        for item in json.loads((REPO / "artifacts/v5/CONTROLLED_EDGE_RESULTS.json").read_text())[
            "results"
        ]["catboost_edge"]["temporal_slices"]
    ]
    checks["technical_catboost_temporal_ap_range"] = all(
        f6(value) in technical for value in (min(temporal_aps), max(temporal_aps))
    )
    checks["technical_resources"] = all(
        value in technical for value in ("1,302.37", "720.86", "10.40", "232.53", "10.22")
    )
    checks["technical_role_counts"] = "295,270" in technical and "59,054" in technical
    checks["technical_feature_count"] = "14-feature" in technical
    checks["technical_uncertainty_spec"] = "1,000" in technical and "24 contiguous" in technical
    checks["technical_environment_versions"] = all(
        value in technical for value in ("616.92", "2.14.0+cu130", "3.2.0", "1.2.10", "8.5.0")
    )
    checks["resume_bullets_decisions"] = (
        "inconclusive" in bullets.lower() and "1,000 paired" in bullets
    )
    checks["readme_no_v5_headline_claim"] = "v5" not in readme.lower()
    pair = [
        row
        for row in aggregate["catboost_tabpfn_disagreement"]
        if row["record_type"] == "DECISION_COHORT"
    ]
    by_cohort = {row["cohort"]: row for row in pair}
    checks["portfolio_disagreement_counts"] = all(
        str(int(by_cohort[cohort]["n"])) in operations
        for cohort in ("CATBOOST_ONLY", "COMPARATOR_ONLY")
    )
    if not all(checks.values()):
        raise RuntimeError(
            f"numeric prose reconciliation failed: {[name for name, ok in checks.items() if not ok]}"
        )
    return {
        "analysis_class": "POSTHOC_DIAGNOSTIC",
        "checks": checks,
        "source_scope": [
            "FINAL_STATUS_V5.md",
            "reports/v5/*.md",
            "README.md",
            "reports/v5_posthoc/EXECUTIVE_SUMMARY.md",
        ],
        "readme_v5_headline_number_claims": [],
        "editorial_defects_preserved_in_sealed_files": [
            {
                "file": "FINAL_STATUS_V5.md",
                "issue": "The appended old paragraph still says PENDING_FINAL_QUALITY_GATES and commit/tag pending, contradicting RUN_STATE_V5 PASS_COMPLETE and the immutable tag.",
            }
        ],
        "ece_estimator_note": "The sealed ECE and existing operational 10-bin equal-width ECE differ; do not substitute one for the other.",
    }


def render(
    canonical: dict[str, Any], inputs: dict[str, Any], agg: dict[str, Any], prose: dict[str, Any]
) -> dict[str, str]:
    models = canonical["models"]
    by_name = {row["model"]: row for row in models}
    cat = by_name["catboost_edge"]
    cat1 = cat["frozen_policy_by_legitimate_friction_budget"]["0.01"]
    product = agg["catboost_product_error_partition"]
    product_by_name = {row["slice"]: row for row in product}
    c = product_by_name["C"]
    w = product_by_name["W"]
    amount = agg["catboost_amount_at_frozen_1pct_policy"]
    worst_cal = agg["robustness_by_model"]["catboost_edge"]["ece"]["worst_qualified_slice"]
    gap = canonical["full_vs_edge_information_gap"]
    diff = canonical["leader_vs_runner_up"]["average_precision_difference"]
    distill = canonical["distillation"]["statistics"]["average_precision_difference"]
    disagreement = {
        row["cohort"]: row
        for row in agg["catboost_tabpfn_disagreement"]
        if row["record_type"] == "DECISION_COHORT"
    }
    overlap_1pct = next(
        row
        for row in agg["catboost_tabpfn_disagreement"]
        if row["record_type"] == "OVERLAP_FRONTIER" and row["capacity"] == 0.01
    )
    temporal_by_name = {row["slice_value"]: row for row in agg["temporal_catboost"]}
    peak_window = temporal_by_name[
        agg["temporal_catboost_max_prior_peak_to_later_trough_ap_drop"]["from"]
    ]
    trough_window = temporal_by_name[
        agg["temporal_catboost_max_prior_peak_to_later_trough_ap_drop"]["to"]
    ]
    drift_num = agg["policy_reference_drift"]["numeric_max_normalized_wasserstein"]
    drift_cat = agg["policy_reference_drift"]["categorical_max_jensen_shannon"]
    reports: dict[str, str] = {}

    performance = []
    resources = []
    thresholds = []
    for row in models:
        metric = row["metrics"]
        policy = row["frozen_policy_by_legitimate_friction_budget"]["0.01"]
        performance.append(
            [
                row["model"],
                row["feature_contract"],
                row["calibrator"],
                f6(metric["average_precision"]),
                f6(metric["roc_auc"]),
                f6(metric["recall_at_fpr_1pct"]),
                f6(policy["fraud_capture"]),
                f6(policy["legitimate_friction"]),
                f6(policy["review_precision"]),
                f6(metric["brier"]),
                f6(metric["ece"]),
            ]
        )
        resources.append(
            [
                row["model"],
                f6(row["fit_seconds"]),
                f6(row["locked_raw_inference_seconds"]),
                row["peak_vram_bytes"] if row["peak_vram_bytes"] is not None else "CPU",
                row["artifact_size_bytes"],
            ]
        )
        thresholds.append(
            [
                row["model"],
                *[
                    format(
                        row["frozen_policy_by_legitimate_friction_budget"][budget]["threshold"],
                        ".17g",
                    )
                    for budget in ("0.001", "0.0025", "0.005", "0.01", "0.02")
                ],
            ]
        )
    audit = title("V5 exact result audit")
    audit += (
        "Source: sealed tag `v5-edge-controlled-external-validated`, corrected Freeze B "
        f"SHA-256 `{canonical['freeze_b_sha256']}`. The JSON table retains full floating-point precision. "
        "Displayed metrics below are rounded to six decimals. All policies use their own frozen global threshold; "
        "capture and friction are observed on `LOCKED_FUTURE_V5`.\n\n"
    )
    audit += (
        table(
            [
                "Model",
                "Contract",
                "Calibrator",
                "AP",
                "ROC-AUC",
                "Recall@1%FPR",
                "Capture@1% policy",
                "Legit. friction",
                "Review yield",
                "Brier",
                "Canonical ECE",
            ],
            performance,
        )
        + "\n\n"
    )
    audit += "## Frozen global policy thresholds\n\n"
    audit += table(["Model", "0.1%", "0.25%", "0.5%", "1%", "2%"], thresholds) + "\n\n"
    audit += "## Resource evidence\n\n"
    audit += (
        table(
            [
                "Model",
                "Development fit s",
                "Locked raw inference s",
                "Development peak VRAM bytes",
                "Artifact bytes",
            ],
            resources,
        )
        + "\n\n"
    )
    audit += (
        "The TabPFN artifact size is its 1,372-byte specification; its separate licensed checkpoint "
        f"is {by_name['tabpfn3_edge']['tabpfn_checkpoint_size_bytes']:,} bytes. "
        "VRAM methods differ (CUDA allocator versus `nvidia-smi` sampling), and timings are WSL experiment measurements, "
        "not physical-device or production latency.\n\n"
        f"**Point-estimate leader:** CatBoost EDGE AP {f6(cat['metrics']['average_precision'])}. "
        f"CatBoost minus TabPFN-3 AP {f6(diff['estimate'])}, paired 95% CI "
        f"[{f6(diff['ci_low'])}, {f6(diff['ci_high'])}]. "
        "**Statistically supported decision:** `INCONCLUSIVE_EDGE`; the interval crosses zero.\n\n"
        f"**Distillation:** distilled AP {f6(by_name['tabm_mini_edge_distilled']['metrics']['average_precision'])} "
        f"versus plain {f6(by_name['tabm_mini_edge_plain']['metrics']['average_precision'])}; "
        f"difference {f6(distill['estimate'])}, paired 95% CI "
        f"[{f6(distill['ci_low'])}, {f6(distill['ci_high'])}]. "
        "Decision `INCONCLUSIVE_DISTILLATION`.\n\n"
        f"**FULL versus EDGE:** V4 FULL AP {f6(gap['metrics']['average_precision'])} versus V5 CatBoost EDGE "
        f"{f6(cat['metrics']['average_precision'])}; descriptive difference {f6(gap['descriptive_average_precision_gap_full_v4_minus_best_edge_v5'])}. "
        "The cohorts and protocols differ, so this is neither a paired ablation nor a causal feature effect.\n\n"
        "`LOCKED_FUTURE_V5` was historically exposed by V4; it is a prespecified public-data temporal reanalysis, "
        "not a virgin holdout. TabPFN-3 is a non-commercial external baseline.\n\n"
        "## Prose reconciliation\n\n"
        f"{len(prose['checks'])} machine-checked substantive number/decision bindings passed across the sealed reports, "
        "status, and existing portfolio summary. `README.md` has no V5 headline numerical claim. "
        "The sealed `FINAL_STATUS_V5.md` retains a stale appended paragraph saying final quality gates and commit/tag are pending; "
        "`RUN_STATE_V5.json` says `PASS_COMPLETE`, and the annotated tag exists. The sealed file was not edited. "
        "Existing operational calibration uses a separate 10-bin equal-width ECE, so its values must not replace canonical ECE.\n"
    )
    reports["V5_RESULT_AUDIT.md"] = audit

    gap_rows = [
        (
            "Exact canonical table and prose",
            "No",
            "Now complete",
            "Yes",
            "None",
            "Use new JSON and audit",
        ),
        (
            "Existing posthoc integrity",
            "Yes",
            "Complete at tag",
            "Yes, historical",
            "Runtime for live recheck",
            "Reuse 90 hash-verified files",
        ),
        (
            "Temporal windows",
            "8 canonical windows",
            "10 requested blocked",
            "8-window diagnostic valid",
            "Aligned scores, labels, TransactionDT",
            "Keep 8-window report; do not relabel",
        ),
        (
            "FIT-derived amount P50/P90/P99",
            "POLICY bins",
            "Requested bins blocked",
            "Old bins valid for old protocol",
            "FIT amounts and locked rows",
            "Keep old amount report, mark distinction",
        ),
        (
            "Product/card/email slices",
            "Yes",
            "Partial",
            "Old definitions valid",
            "Full rows for FIT-only definitions",
            "Reuse supported old slices",
        ),
        (
            "Missingness 0/1/2/3+",
            "1-2/3-5/6+",
            "Requested bins blocked",
            "Old bins valid",
            "EDGE raw missingness",
            "Do not infer finer bins",
        ),
        (
            "Category novelty count",
            "Unseen-category rate",
            "Blocked",
            "Rate valid",
            "FIT categories and locked rows",
            "Retain drift rate only",
        ),
        (
            "Numeric OOD bands",
            "No",
            "Blocked",
            "No result",
            "FIT distributions and locked rows",
            "Future diagnostic only",
        ),
        (
            "Predefined intersections",
            "Several",
            "Partial",
            "Old intersections valid",
            "New bins and rows",
            "Apply strict support to old tables only",
        ),
        (
            "Frozen-budget slice policy",
            "Global five budgets; slice 1%",
            "Other slice budgets blocked",
            "Existing global and 1% valid",
            "Aligned scores/labels",
            "Report global budgets and 1% hotspots",
        ),
        (
            "Amount-weighted capture",
            "Yes",
            "Global 1% now reconciled",
            "Yes, TransactionAmt only",
            "None for old bins",
            "Report count and amount separately",
        ),
        (
            "Error decomposition/Pareto",
            "Coded FP/FN",
            "Aggregate now complete",
            "Yes, descriptive",
            "Full rows for feature distributions",
            "Report ProductCD shares",
        ),
        (
            "Model disagreement",
            "Frozen-decision cohorts/overlap",
            "Absolute tails blocked",
            "Existing cohorts valid",
            "All aligned calibrated scores",
            "No ensemble",
        ),
        (
            "Calibration by slice",
            "Overall, time, amount, missingness, ProductCD",
            "OOD/card/high tail blocked",
            "Old 10-bin estimator valid",
            "Scores, labels, OOD bands",
            "Do not substitute for canonical ECE",
        ),
        (
            "FIT-reference drift",
            "POLICY-reference drift",
            "FIT reference blocked",
            "Old drift valid",
            "FIT feature rows",
            "Label reference explicitly",
        ),
        (
            "Error tree/FDR",
            "No",
            "Blocked",
            "No discovery claim",
            "All labeled rows/features",
            "Future exploratory analysis",
        ),
        (
            "Uncertainty",
            "24-block intervals for temporal AP/capture",
            "Other metrics blocked",
            "Existing intervals valid",
            "Aligned rows/TransactionDT",
            "No tiny-slice ranking",
        ),
        (
            "Worst-slice dashboard",
            "Partial",
            "Now complete for old slices",
            "Descriptive, overlapping slices",
            "None for old definitions",
            "Use strict 2000/50 support",
        ),
        (
            "Monitoring runbook",
            "Alert taxonomy/spec",
            "Now expanded",
            "Illustrative only",
            "Prospective production baselines",
            "Assign windows, owners, actions",
        ),
        (
            "Legacy JSON interoperability",
            "Slice definitions use Infinity tokens",
            "Strict JSON blocked in old artifact",
            "Python-era evidence remains hash-valid",
            "No missing scientific input",
            "Preserve old tag; use strict JSON for new package",
        ),
    ]
    gap_report = title("V5 posthoc gap audit")
    gap_report += (
        f"Sealed tag `{canonical['sealed_tag']}` at `{canonical['sealed_commit']}`; operational tag "
        "`v5-operational-diagnostics-validated` at `400d1c42371083880ec6c3ba7400cae2ac4130e4`. "
        f"All 90 files in the existing posthoc manifest hash-match. The current runtime has "
        f"{inputs['runtime_present']}/{inputs['runtime_manifest_files']} sealed runtime files. "
        "No Git-LFS filter is configured and no `.npy`/`.npz` arrays are tracked. Coded FP/FN case tables "
        "contain only selected error rows; they cannot recreate full predictions.\n\n"
    )
    gap_report += (
        table(
            [
                "Analysis",
                "Already exists",
                "Complete for request",
                "Scientifically valid",
                "Missing inputs",
                "Action",
            ],
            [list(r) for r in gap_rows],
        )
        + "\n\n"
    )
    gap_report += (
        "The repository Parquet artifacts are available and hash-verified, but the historical posthoc canonical "
        "runtime recheck cannot be repeated here. Two repository files in that historical manifest (`.gitattributes`, "
        "`uv.lock`) changed in later versions; their bytes at the sealed tag match the historical hashes. "
        "New row-level requests are `BLOCKED_MISSING_ROW_LEVEL_EVIDENCE`. No prediction regeneration or training was performed.\n"
    )
    gap_report += (
        "\nThe existing `artifacts/v5_posthoc/SLICE_DEFINITIONS.json` uses nonstandard "
        "`Infinity`/`-Infinity` tokens. It remains hash-valid historical evidence, but fails strict JSON parsing. "
        "All newly created JSON artifacts use strict finite serialization.\n"
    )
    gap_report += (
        "\n## Offline verification\n\n"
        "```bash\n"
        "uv run --no-project --with duckdb python scripts/v5_posthoc_slicing_audit.py --verify\n"
        "uv run --no-project --with duckdb python scripts/v5_posthoc_slicing_reports.py --verify\n"
        "uv run --no-project --with matplotlib python scripts/v5_posthoc_slicing_figures.py --verify\n"
        "```\n\n"
        "These read the sealed Git blobs and validated aggregate Parquet files; they do not load a model.\n"
    )
    reports["GAP_AUDIT.md"] = gap_report

    score = title("Supported slice robustness scorecard")
    score += (
        "Re-analysis of the already validated 8-window/ POLICY-bin aggregate Parquet only. Primary support: "
        "n ≥ 2,000 and fraud positives ≥ 50. Marginal families are temporal, amount, ProductCD, card4, card6, "
        "email pattern, and missingness. Families overlap; these percentiles describe reported slice values, "
        "not an independent population or a model-ranking score.\n\n"
    )
    for field, label, overall_key, slice_key in (
        ("average_precision", "Average precision", "average_precision", "average_precision"),
        (
            "fraud_capture",
            "Frozen-policy fraud capture",
            "fraud_capture",
            "frozen_policy_fraud_capture",
        ),
        (
            "legitimate_friction",
            "Legitimate friction",
            "legitimate_friction",
            "legitimate_friction",
        ),
        ("ece", "10-bin equal-width ECE", "ece_10_equal_width", "ece"),
    ):
        records = []
        for model in [m["model"] for m in models]:
            data = agg["robustness_by_model"][model]
            metric = data[field]
            worst = metric["worst_qualified_slice"]
            records.append(
                [
                    model,
                    data["qualified_slice_count"],
                    f6(data["overall"][overall_key]),
                    f6(metric["median_slice"]),
                    f6(metric["p10_slice"]),
                    f6(metric["p90_slice"]),
                    f6(worst[slice_key]),
                    f"{worst['slice_family']}={worst['slice_value']} (n={worst['n']}, fraud={worst['fraud_count']})",
                ]
            )
        score += (
            f"## {label}\n\n"
            + table(
                ["Model", "Slices", "Overall", "Median", "P10", "P90", "Worst", "Worst cohort"],
                records,
            )
            + "\n\n"
        )
    score += (
        "For AP/capture, low is adverse; for friction/ECE, high is adverse. Overall ECE in this table uses "
        "the same operational 10-bin estimator as the slices, not the sealed ECE estimator. Existing temporal "
        "AP/capture intervals live in `temporal_slice_metrics.parquet`; this dashboard does not imply that "
        "the worst point estimate is significantly worse. Requested FIT-derived and 10-window dashboards remain blocked.\n\n"
    )
    intersection = agg["existing_requested_intersections_by_model"]["catboost_edge"]
    worst_intersection = intersection["worst_friction"]
    score += (
        "## Existing predefined intersections\n\n"
        f"Under the same primary support gate, CatBoost has {intersection['qualified_count']} reportable "
        "rows among the three requested intersection families represented by the old diagnostic definitions: "
        f"{intersection['qualified_by_family']['temporal_slice__x__amount_quantile_bin']} time × amount, "
        f"{intersection['qualified_by_family']['ProductCD__x__amount_quantile_bin']} ProductCD × amount, "
        f"and {intersection['qualified_by_family']['card4__x__card6']} card4 × card6. "
        f"The highest observed legitimate friction is {percent(worst_intersection['legitimate_friction'], 3)} "
        f"in `{worst_intersection['slice_value']}` (n={worst_intersection['n']:,}, "
        f"fraud={worst_intersection['fraud_count']:,}). Legacy lower-support intersections were suppressed "
        "under their earlier rule, so the requested exploratory 500/20 tier cannot be restored from aggregate "
        "tables. Missingness × amount and OOD × time require row-level evidence.\n"
    )
    reports["SLICE_SCORECARD.md"] = score

    policy = title("Frozen policy and customer-friction audit")
    policy += (
        "The five rows below are CatBoost's **global frozen** legitimate-friction budgets from the sealed "
        "locked readout. The JSON table contains the same five budgets for every model. A budget is a POLICY "
        "selection target; observed locked friction can differ.\n\n"
    )
    policy += (
        table(
            [
                "Budget",
                "Threshold",
                "Observed legitimate friction",
                "Fraud capture",
                "Reviews",
                "Review yield",
            ],
            [
                [
                    percent(float(b), 2),
                    format(
                        cat["frozen_policy_by_legitimate_friction_budget"][b]["threshold"], ".17g"
                    ),
                    percent(
                        cat["frozen_policy_by_legitimate_friction_budget"][b][
                            "legitimate_friction"
                        ],
                        3,
                    ),
                    percent(
                        cat["frozen_policy_by_legitimate_friction_budget"][b]["fraud_capture"], 3
                    ),
                    cat["frozen_policy_by_legitimate_friction_budget"][b]["review_count"],
                    percent(
                        cat["frozen_policy_by_legitimate_friction_budget"][b]["review_precision"], 2
                    ),
                ]
                for b in ("0.001", "0.0025", "0.005", "0.01", "0.02")
            ],
        )
        + "\n\n"
    )
    policy += (
        f"At the frozen 1% threshold, ProductCD `C` has {percent(agg['robustness_by_model']['catboost_edge']['legitimate_friction']['worst_qualified_slice']['legitimate_friction'], 3)} "
        f"legitimate friction (n={c['n']:,}, fraud={c['fraud_count']:,}) and contributes {c['false_positives']}/{agg['catboost_overall_confusion_counts']['fp']} "
        f"false positives ({percent(c['share_of_all_false_positives'])}). "
        "This is a product-code slice, not a causal explanation. The existing `operational_frontier.parquet` "
        "contains separate top-transaction-capacity what-ifs; those are not the canonical legitimate-friction policies. "
        "Slice × budget heatmaps beyond 1% require missing aligned row-level predictions. "
        "A new block-bootstrap interval for this cohort cannot be computed without those rows.\n"
    )
    reports["POLICY_AND_FRICTION_ANALYSIS.md"] = policy

    error = title("Frozen-decision error concentration")
    confusion = agg["catboost_overall_confusion_counts"]
    error += (
        f"CatBoost at its global frozen 1% threshold: TP {confusion['tp']:,}, FP {confusion['fp']:,}, "
        f"FN {confusion['fn']:,}, TN {confusion['tn']:,}. ProductCD partitions the 59,054 locked rows, "
        "so its FP and FN contributions sum exactly to the overall counts. ProductCD `H` falls below "
        "the requested primary n gate and is shown as exploratory for completeness.\n\n"
    )
    error += (
        table(
            ["ProductCD", "Support", "n", "Fraud", "FP", "FP share", "FN", "FN share"],
            [
                [
                    row["slice"],
                    row["support"],
                    row["n"],
                    row["fraud_count"],
                    row["false_positives"],
                    percent(row["share_of_all_false_positives"]),
                    row["false_negatives"],
                    percent(row["share_of_all_false_negatives"]),
                ]
                for row in product
            ],
        )
        + "\n\n"
    )
    error += (
        f"**Friction hotspot:** ProductCD `C` contributes {c['false_positives']} of {confusion['fp']} FP. "
        f"**Missed-fraud hotspot:** ProductCD `W` contributes {w['false_negatives']} of {confusion['fn']} FN "
        f"({percent(w['share_of_all_false_negatives'])}). "
        "These are counts and shares, not causal feature effects. The validated coded FP/FN tables support "
        "additional existing heatmaps; full FN-vs-TP and FP-vs-TN feature-distribution comparisons need all rows. "
        "See the [ProductCD FP/FN Pareto](figures/fn_fp_productcd_pareto.png). "
        "No new slice interval was estimable from aggregate counts.\n"
    )
    reports["ERROR_ANALYSIS.md"] = error

    amt = title("Transaction-amount-weighted capture")
    amt += (
        "At CatBoost's frozen global 1% legitimate-friction threshold, the existing POLICY-bin table "
        f"partitions {amount['n']:,} locked transactions and {amount['fraud_count']:,} fraud transactions. "
        f"Count capture is {percent(amount['count_weighted_capture'], 4)}. Captured fraud TransactionAmt is "
        f"{amount['captured_fraud_transaction_amount']:.3f} of {amount['total_fraud_transaction_amount']:.3f} "
        f"total fraud TransactionAmt, or {percent(amount['amount_weighted_capture'], 4)}. "
        f"Legitimate TransactionAmt routed to review is {amount['legitimate_transaction_amount_routed_to_review']:.3f}. "
        "TransactionAmt has no assigned currency here and is not observed loss, prevented loss, dollars saved, "
        "or business impact. The existing `AMOUNT_VALUE_DIAGNOSTICS.md` contains POLICY-derived amount-bin detail; "
        "FIT-derived P50/P90/P99 bands require absent FIT and locked row-level inputs. "
        "See the [count versus amount capture figure](figures/count_vs_amount_capture.png).\n"
    )
    reports["AMOUNT_WEIGHTED_ANALYSIS.md"] = amt

    drift = title("Drift and OOD evidence boundary")
    drift += (
        "The validated operational diagnostics compare **POLICY** with `LOCKED_FUTURE_V5`. They do not use "
        "FIT as reference. The largest normalized Wasserstein statistic is "
        f"`{drift_num['feature']}` = {f6(drift_num['normalized_wasserstein'])} "
        f"(POLICY-reference PSI {f6(drift_num['psi'])}, missing-rate change "
        f"{percent(drift_num['missing_rate_change'], 3)}). The largest categorical "
        f"Jensen–Shannon divergence is `{drift_cat['feature']}` = {f6(drift_cat['jensen_shannon'])}; "
        f"its unseen-category rate is {percent(drift_cat['unseen_category_rate'], 3)}. "
        "These are descriptive feature-distribution signals; the legacy severity label is an internal rule. "
        "FIT-reference drift, FIT P1–P99 numeric OOD bands, novelty counts, and OOD performance are "
        "`BLOCKED_MISSING_ROW_LEVEL_EVIDENCE`.\n\n"
        "**Label-free early warning:** schema, missingness, unseen categories, feature/score drift, review volume, "
        "and GPU/runtime health. **Label-available monitoring:** AP, capture, legitimate friction, review yield, "
        "Brier/ECE, and FP/FN concentration after the outcome window matures. "
        "No attribution was recomputed; existing CatBoost attribution is retained as a non-causal diagnostic.\n"
    )
    reports["DRIFT_AND_OOD.md"] = drift

    runbook = title("Illustrative fraud-model monitoring runbook")
    runbook += (
        "Every threshold below is an **ILLUSTRATIVE_OPERATIONAL_GUARDRAIL**, not a validated production "
        "threshold. Set production limits prospectively from new operating data, label maturation, capacity, "
        "and an approved response plan. Do not change the frozen V5 model or thresholds on this evidence.\n\n"
    )
    monitor_rows = [
        (
            "Input missingness",
            "Hourly/daily",
            "FIT/approved current reference",
            "Per-field missing rate",
            "+2 percentage points",
            "+5 points or schema break",
            "No",
            "Data platform",
            "Inspect upstream schema and backfill; hold invalid batches",
        ),
        (
            "Unseen categories",
            "Daily",
            "FIT category map",
            "Unseen rate",
            "2× baseline or +1 point",
            "4× or +3 points",
            "No",
            "Feature owner",
            "Check encoder fallback and source changes",
        ),
        (
            "Feature drift",
            "Daily/weekly",
            "FIT when restored; POLICY historical",
            "Categorical JS / numeric PSI",
            "JS ≥0.05 or PSI ≥0.10",
            "JS ≥0.10 or PSI ≥0.20",
            "No",
            "ML monitoring",
            "Inspect mix and missingness; open investigation",
        ),
        (
            "Prediction drift",
            "Daily",
            "Frozen-score baseline",
            "Score PSI / high-risk share",
            "PSI ≥0.10 or +20% high-risk",
            "PSI ≥0.20 or +40%",
            "No",
            "ML monitoring",
            "Correlate with input drift and volume",
        ),
        (
            "Review volume",
            "Hourly/daily",
            f"{cat1['review_count']} per 59,054 historical rows",
            "Queue count and rate",
            "+20% vs capacity plan",
            "+40% or queue breach",
            "No",
            "Fraud operations",
            "Staff queue; check false-positive mix",
        ),
        (
            "Legitimate friction",
            "Matured daily/weekly",
            percent(cat1["legitimate_friction"], 3) + " historical",
            "FP / legitimate rows",
            ">1.25× reference",
            ">1.5× reference",
            "Yes",
            "Fraud policy",
            "Investigate cohorts; do not silently retune",
        ),
        (
            "Fraud capture",
            "Matured weekly",
            percent(cat1["fraud_capture"], 3) + " historical",
            "TP / fraud rows",
            "<0.8× reference",
            "<0.6× reference",
            "Yes",
            "Fraud science",
            "Audit missed-fraud mix and label delay",
        ),
        (
            "Review yield",
            "Matured weekly",
            percent(cat1["review_precision"], 2) + " historical",
            "TP / reviews",
            "<0.8× reference",
            "<0.6× reference",
            "Yes",
            "Fraud operations",
            "Review queue quality and denominator shifts",
        ),
        (
            "Calibration",
            "Matured monthly",
            f"Canonical Brier {f6(cat['metrics']['brier'])}; ECE {f6(cat['metrics']['ece'])}",
            "Brier / same-estimator ECE",
            ">1.5× reference",
            ">2× reference",
            "Yes",
            "ML validation",
            "Check label maturity and calibration drift",
        ),
        (
            "Slice degradation",
            "Matured weekly/monthly",
            "Supported frozen cohorts",
            "AP/capture/friction with support",
            "≥20% adverse shift twice",
            "≥40% or 3 windows",
            "Yes",
            "ML validation",
            "Investigate ProductCD/amount/time; no slice threshold",
        ),
        (
            "GPU/runtime health",
            "Before/after each heavy job",
            "1 GPU, idle; clean Windows baseline",
            "NVML processes, VRAM, Event 13",
            "Unexpected GPU process",
            "New FECS Event 13",
            "No",
            "Platform/SRE",
            "Pause heavy jobs; record PID, command, phase, versions",
        ),
    ]
    runbook += (
        table(
            [
                "Signal",
                "Window",
                "Baseline",
                "Metric",
                "Warning",
                "Critical",
                "Labels",
                "Owner",
                "Action",
            ],
            [list(row) for row in monitor_rows],
        )
        + "\n\n"
    )
    runbook += (
        "Apply minimum support (at least 2,000 rows and 50 fraud cases for primary slice alerts), "
        "consecutive-window logic, delayed-label backfill, and source-data checks before escalation. "
        "An NVIDIA FECS Event 13 is an immediate `BLOCKED_GPU_STABILITY` gate, independent of a process exit code.\n"
    )
    reports["OPERATIONAL_MONITORING_RUNBOOK.md"] = runbook

    summary = title("V5 posthoc failure and monitoring summary")
    summary += (
        f"**Scientific boundary.** CatBoost is the AP point-estimate leader ({f6(cat['metrics']['average_precision'])}); "
        f"its paired AP interval versus TabPFN-3 is [{f6(diff['ci_low'])}, {f6(diff['ci_high'])}]. "
        "The controlled decision remains `INCONCLUSIVE_EDGE`; distillation remains `INCONCLUSIVE_DISTILLATION`.\n\n"
        f"**Temporal.** In the existing eight windows, CatBoost AP falls by "
        f"{f6(agg['temporal_catboost_max_prior_peak_to_later_trough_ap_drop']['drop'])} "
        f"from {agg['temporal_catboost_max_prior_peak_to_later_trough_ap_drop']['from']} to "
        f"{agg['temporal_catboost_max_prior_peak_to_later_trough_ap_drop']['to']}. "
        f"The existing within-window block intervals are [{f6(peak_window['ap_ci_low'])}, "
        f"{f6(peak_window['ap_ci_high'])}] and [{f6(trough_window['ap_ci_low'])}, "
        f"{f6(trough_window['ap_ci_high'])}]. This is a posthoc point-estimate trajectory, "
        "not a paired significant change test.\n\n"
        f"**Friction and missed fraud.** ProductCD `C` contributes {c['false_positives']} of 590 FP; "
        f"ProductCD `W` contributes {w['false_negatives']} of 1,913 FN at CatBoost's global frozen 1% threshold. "
        f"The highest supported 10-bin ECE is {f6(worst_cal['ece'])} in "
        f"{worst_cal['slice_family']} `{worst_cal['slice_value']}`.\n\n"
        f"**Drift and disagreement.** POLICY-reference `dist1` normalized Wasserstein is "
        f"{f6(drift_num['normalized_wasserstein'])}. CatBoost-only and TabPFN-only decisions contain "
        f"{int(disagreement['CATBOOST_ONLY']['n'])} and {int(disagreement['COMPARATOR_ONLY']['n'])} rows "
        f"with observed fraud prevalence {percent(disagreement['CATBOOST_ONLY']['fraud_prevalence'])} "
        f"and {percent(disagreement['COMPARATOR_ONLY']['fraud_prevalence'])}. The top-1% risk-set Jaccard "
        f"is {f6(overlap_1pct['top_risk_jaccard'])}; across frozen decisions, "
        f"CatBoost alone errs on {int(overlap_1pct['left_error_only'])} rows, TabPFN alone on "
        f"{int(overlap_1pct['right_error_only'])}, and both on {int(overlap_1pct['both_error'])}. "
        "These are descriptive overlaps; no ensemble was built.\n\n"
        f"**Amount.** Count capture {percent(amount['count_weighted_capture'], 3)} versus "
        f"TransactionAmt-weighted capture {percent(amount['amount_weighted_capture'], 3)}. "
        "TransactionAmt is not observed loss.\n\n"
        "**Limit.** The current WSL runtime contains none of the 65 sealed runtime files. New FIT-derived/row-level "
        "slicing, OOD, ten-window temporal analysis, disagreement tails, and per-budget slice maps are blocked. "
        "Existing validated posthoc artifacts were reused; no GPU process, training, or prediction generation occurred.\n"
    )
    reports["POSTHOC_EXECUTIVE_SUMMARY.md"] = summary

    portfolio = title("Portfolio-safe V5 interpretation")
    portfolio += (
        "A public IEEE-CIS 14-feature controlled EDGE comparison recovered nine valid model artifacts, "
        "froze model-specific calibration and global fraud-review policies, and evaluated seven finalists "
        "on a prespecified temporal reanalysis. CatBoost had the highest AP point estimate; paired uncertainty "
        "did not resolve a winner. A controlled plain-versus-distilled TabM-mini comparison was likewise "
        "inconclusive. Posthoc operational diagnostics exposed time variation, ProductCD friction and "
        "missed-fraud concentration, calibration heterogeneity, drift signals, and model disagreement. "
        "They motivate monitoring and future protocols, not a revised V5 decision.\n\n"
        "**Future hypotheses:** `FUTURE_HYPOTHESIS_ENSEMBLE` for CatBoost/TabPFN complementarity; "
        "prospective review-capacity and drift-trigger designs; new untouched chronological data for "
        "FIT-reference OOD and ten-window diagnostics. Each requires a new protocol and evidence.\n\n"
        "No Apple proprietary data, internal architecture, production impact, Apple-device latency, "
        "commercial TabPFN deployment, demographic fairness, causal feature effect, or financial-loss claim follows.\n"
    )
    reports["PORTFOLIO_INTERPRETATION.md"] = portfolio
    return reports


def claim_ledger(canonical: dict[str, Any], aggregate: dict[str, Any]) -> dict[str, Any]:
    product = {row["slice"]: row for row in aggregate["catboost_product_error_partition"]}
    confusion = aggregate["catboost_overall_confusion_counts"]
    return {
        "analysis_class": "POSTHOC_DIAGNOSTIC",
        "sealed_decision": canonical["controlled_edge_decision"],
        "sealed_distillation_decision": canonical["distillation"]["decision"],
        "claims": [
            {
                "id": "S-01",
                "class": "SEALED_CANONICAL",
                "claim": "CatBoost is the AP point-estimate leader; controlled result inconclusive.",
                "source": "artifacts/v5/CONTROLLED_EDGE_RESULTS.json",
            },
            {
                "id": "S-02",
                "class": "SEALED_CANONICAL",
                "claim": "Plain versus distilled TabM-mini is inconclusive.",
                "source": "artifacts/v5/CONTROLLED_EDGE_RESULTS.json",
            },
            {
                "id": "S-03",
                "class": "DESCRIPTIVE_POSTHOC",
                "claim": "CatBoost eight-window AP has a prior-peak to later-trough drop.",
                "source": "artifacts/v5_posthoc/AGGREGATE_FAILURE_AUDIT.json",
            },
            {
                "id": "S-04",
                "class": "DESCRIPTIVE_POSTHOC",
                "claim": f"ProductCD C contributes {product['C']['false_positives']} of {confusion['fp']} false positives.",
                "source": "artifacts/v5_posthoc/AGGREGATE_FAILURE_AUDIT.json",
            },
            {
                "id": "S-05",
                "class": "DESCRIPTIVE_POSTHOC",
                "claim": f"ProductCD W contributes {product['W']['false_negatives']} of {confusion['fn']} false negatives.",
                "source": "artifacts/v5_posthoc/AGGREGATE_FAILURE_AUDIT.json",
            },
            {
                "id": "S-06",
                "class": "DESCRIPTIVE_POSTHOC",
                "claim": "POLICY-reference dist1 distribution drift is observed; FIT-reference OOD is unavailable.",
                "source": "artifacts/v5_posthoc/feature_drift.parquet",
            },
            {
                "id": "S-07",
                "class": "DESCRIPTIVE_POSTHOC",
                "claim": "TransactionAmt-weighted capture differs from transaction-count capture.",
                "source": "artifacts/v5_posthoc/AGGREGATE_FAILURE_AUDIT.json",
            },
            {
                "id": "S-08",
                "class": "EXPLORATORY_POSTHOC",
                "claim": "CatBoost-only and TabPFN-only frozen-decision cohorts differ.",
                "source": "artifacts/v5_posthoc/disagreement_metrics.parquet",
            },
            {
                "id": "S-09",
                "class": "FUTURE_HYPOTHESIS",
                "claim": "Test any complementary ensemble only under a successor protocol.",
                "source": "reports/v5_posthoc/PORTFOLIO_INTERPRETATION.md",
            },
        ],
        "prohibited": [
            "change sealed V5 decisions or frozen thresholds",
            "claim model superiority",
            "claim Apple production impact",
            "treat TransactionAmt as financial loss",
            "claim causal FULL-versus-EDGE ablation",
            "claim demographic fairness without demographics",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = build()
    for name, record in data.items():
        expected = (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        if (OUT / name).read_bytes() != expected:
            raise RuntimeError(f"source aggregate audit must be regenerated: {name}")
    canonical = data["CANONICAL_METRIC_TABLE.json"]
    inputs = data["POSTHOC_INPUT_MANIFEST.json"]
    aggregate = data["AGGREGATE_FAILURE_AUDIT.json"]
    prose = prose_reconciliation(canonical, aggregate)
    documents = render(canonical, inputs, aggregate, prose)
    json_outputs = {
        "PROSE_NUMBER_RECONCILIATION.json": prose,
        "POSTHOC_SLICING_CLAIM_LEDGER.json": claim_ledger(canonical, aggregate),
    }
    allowed = {
        "SEALED_CANONICAL",
        "DESCRIPTIVE_POSTHOC",
        "EXPLORATORY_POSTHOC",
        "FUTURE_HYPOTHESIS",
    }
    for claim in json_outputs["POSTHOC_SLICING_CLAIM_LEDGER.json"]["claims"]:
        if claim["class"] not in allowed or not (REPO / claim["source"]).is_file():
            raise RuntimeError(f"invalid or unbound claim: {claim['id']}")
    for name, record in json_outputs.items():
        encoded = (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        path = OUT / name
        if args.write:
            path.write_bytes(encoded)
        elif not path.is_file() or path.read_bytes() != encoded:
            raise RuntimeError(f"output mismatch: {path}")
    for name, content in documents.items():
        path = REPORTS / name
        encoded = content.encode()
        if args.write:
            path.write_bytes(encoded)
        elif not path.is_file() or path.read_bytes() != encoded:
            raise RuntimeError(f"output mismatch: {path}")
    print(json.dumps({"status": "PASS", "reports": len(documents), "json": len(json_outputs)}))


if __name__ == "__main__":
    main()
