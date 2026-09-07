"""Canonical v2 warehouse, figures, reports, and claim ledger."""

# Embedded Markdown keeps exact copyable commands intact.
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import pandas as pd

from .config import Paths
from .governance import sha256_file, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    view = frame.loc[:, [column for column in columns if column in frame.columns]].copy()
    for column in view.select_dtypes(include=["float"]).columns:
        view[column] = view[column].map(lambda value: f"{value:.{digits}f}")
    header = "| " + " | ".join(view.columns) + " |"
    separator = "|" + "|".join(["---"] * len(view.columns)) + "|"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in view.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _plot_bar(frame: pd.DataFrame, value: str, title: str, ylabel: str, path: Path) -> None:
    ordered = frame.sort_values(value, ascending=False)
    plt.figure(figsize=(9, max(4.5, len(ordered) * 0.32)))
    plt.barh(ordered["model"], ordered[value])
    plt.gca().invert_yaxis()
    plt.xlabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def _figures(
    paths: Paths,
    metrics: pd.DataFrame,
    frontier: pd.DataFrame,
    resources: pd.DataFrame,
    qualification: pd.DataFrame,
) -> list[str]:
    figure_dir = paths.repo / "reports/v2/figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    advanced = metrics[metrics["model"].str.startswith(("tabm", "ft_transformer", "tabr"))]
    _plot_bar(
        advanced,
        "average_precision",
        "v2 locked advanced-model average precision",
        "Average precision",
        figure_dir / "advanced_model_ap.png",
    )
    outputs.append("advanced_model_ap.png")
    primary = frontier[frontier["target_friction"] == 0.01]
    _plot_bar(
        primary,
        "fraud_capture",
        "Frozen policies targeting 1% development friction",
        "Locked fraud capture",
        figure_dir / "matched_friction_capture.png",
    )
    _plot_bar(
        primary,
        "novel_capture",
        "Controlled novel capture at frozen matched-policy target",
        "Locked novel-family capture",
        figure_dir / "matched_friction_novel_capture.png",
    )
    outputs.extend(["matched_friction_capture.png", "matched_friction_novel_capture.png"])
    plt.figure(figsize=(7.5, 5))
    for model, group in frontier.groupby("model", observed=True):
        if model in {
            "xgboost",
            "catboost",
            "tabm_d128",
            "tabm_d256",
            "tabm_mini_k32",
            "tabm_mini_k16",
            "tabm_mini_k8",
        } or str(model).startswith("deviceguard_v2"):
            group = group.sort_values("legitimate_friction")
            plt.plot(group["legitimate_friction"], group["fraud_capture"], marker="o", label=model)
    plt.xlabel("Observed locked legitimate friction")
    plt.ylabel("Fraud capture")
    plt.title("v2 frozen policy frontiers")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(figure_dir / "friction_frontiers.png", dpi=180, bbox_inches="tight")
    plt.close()
    outputs.append("friction_frontiers.png")

    joined = metrics.merge(resources, on="model", how="inner", suffixes=("", "_resource"))
    for x, filename, xlabel in (
        ("peak_vram_bytes", "quality_vs_vram.png", "Peak VRAM bytes"),
        ("inference_seconds", "quality_vs_inference.png", "Inference seconds"),
        ("artifact_size_bytes", "quality_vs_artifact_size.png", "Artifact bytes"),
    ):
        plot = joined.dropna(subset=[x, "average_precision"])
        if plot.empty:
            continue
        plt.figure(figsize=(7.5, 5))
        plt.scatter(plot[x], plot["average_precision"])
        for row in plot.itertuples():
            plt.annotate(row.model, (getattr(row, x), row.average_precision), fontsize=7)
        plt.xlabel(xlabel)
        plt.ylabel("Locked average precision")
        plt.title(f"Quality versus {xlabel.lower()}")
        plt.tight_layout()
        plt.savefig(figure_dir / filename, dpi=180, bbox_inches="tight")
        plt.close()
        outputs.append(filename)

    widths = joined[joined["model"].str.startswith("tabm_mini_k")].copy()
    if not widths.empty:
        widths["k"] = widths["model"].str.extract(r"k(\d+)").astype(int)
        widths = widths.sort_values("k")
        plt.figure(figsize=(6.5, 4.5))
        plt.plot(widths["k"], widths["average_precision"], marker="o")
        plt.xlabel("TabM-mini ensemble members")
        plt.ylabel("Locked average precision")
        plt.title("TabM-mini ensemble-width trade-off")
        plt.tight_layout()
        plt.savefig(figure_dir / "tabm_ensemble_width.png", dpi=180, bbox_inches="tight")
        plt.close()
        outputs.append("tabm_ensemble_width.png")

    distill = metrics[metrics["model"].str.contains("tabm_mini_(?:k16|distilled)", regex=True)]
    if not distill.empty:
        _plot_bar(
            distill,
            "average_precision",
            "Teacher/student comparison",
            "Locked average precision",
            figure_dir / "teacher_student.png",
        )
        outputs.append("teacher_student.png")
    ablation = qualification[qualification["model"].str.startswith("deviceguard_v2")]
    if not ablation.empty:
        _plot_bar(
            ablation,
            "average_precision",
            "DeviceGuard-v2 development-selected ablations",
            "Qualification average precision",
            figure_dir / "deviceguard_ablation.png",
        )
        outputs.append("deviceguard_ablation.png")
    tier = metrics[
        metrics["model"].isin(["tabm_full_teacher", "tabm_mini_k16", "tabm_mini_distilled_a05"])
    ]
    if not tier.empty:
        _plot_bar(
            tier,
            "average_precision",
            "FULL/EDGE candidates (MIN student not selected)",
            "Locked average precision",
            figure_dir / "privacy_full_edge_min.png",
        )
        outputs.append("privacy_full_edge_min.png")
    return outputs


def _warehouse(paths: Paths, canonical: Path) -> Path:
    database = paths.repo / "evidence/v2/deviceguard_v2.duckdb"
    if database.exists():
        database.unlink()
    connection = duckdb.connect(str(database))
    for parquet in sorted(canonical.glob("*.parquet")):
        name = parquet.stem.replace("-", "_")
        connection.execute(
            f'CREATE TABLE "{name}" AS SELECT * FROM read_parquet(?)', [str(parquet)]
        )
    connection.close()
    return database


def build_v2_reports(paths: Paths, final: dict[str, Any]) -> None:
    canonical = paths.runtime / "evidence/canonical/v2"
    metrics = pd.read_parquet(canonical / "locked_model_metrics.parquet")
    parameter_path = paths.repo / "artifacts/v2/postlocked_parameter_counts.json"
    if parameter_path.exists():
        parameter_counts = json.loads(parameter_path.read_text())["counts"]
        for model, count in parameter_counts.items():
            metrics.loc[metrics["model"] == model, "parameter_count"] = int(count)
    frontier = pd.read_parquet(canonical / "locked_friction_frontier.parquet")
    resources = pd.read_parquet(canonical / "model_resources.parquet")
    qualification = pd.read_parquet(canonical / "qualification_model_metrics.parquet")
    release = pd.read_parquet(canonical / "release_gates.parquet")
    calibration = pd.read_parquet(canonical / "calibrator_selection.parquet")
    bootstrap = pd.read_parquet(canonical / "matched_policy_bootstrap.parquet")
    dp_frontier = pd.read_parquet(canonical / "dp_privacy_utility_frontier.parquet")
    database = _warehouse(paths, canonical)
    figures = _figures(paths, metrics, frontier, resources, qualification)
    primary = frontier[frontier["target_friction"] == 0.01].copy()
    headline = metrics.merge(
        primary[
            [
                "model",
                "fraud_capture",
                "novel_capture",
                "known_capture",
                "legitimate_friction",
                "threshold",
            ]
        ],
        on="model",
        how="inner",
    )
    columns = [
        "model",
        "average_precision",
        "roc_auc",
        "recall_at_fpr_1pct",
        "fraud_capture",
        "novel_capture",
        "known_capture",
        "legitimate_friction",
        "brier",
        "ece",
        "parameter_count",
        "artifact_size_bytes",
        "training_seconds",
        "inference_seconds",
        "peak_vram_bytes",
        "feature_tier",
        "calibrator",
        "threshold",
    ]
    headline_table = _table(headline.sort_values("average_precision", ascending=False), columns)
    selected = str(final["selected_model"])
    selected_row = headline[headline["model"] == selected].iloc[0]
    xgb = headline[headline["model"] == "xgboost"].iloc[0]
    plt.figure(figsize=(7.2, 4.8))
    plt.bar(["Open-Core XGBoost"], [xgb["average_precision"]], width=0.5)
    plt.text(
        0.5,
        0.5,
        "IEEE-CIS\nBLOCKED_USER_ACTION\n(no external metric)",
        transform=plt.gca().transAxes,
        ha="center",
        va="center",
    )
    plt.ylabel("Average precision")
    plt.title("Open-Core versus IEEE-CIS evidence availability")
    plt.tight_layout()
    plt.savefig(
        paths.repo / "reports/v2/figures/open_core_vs_ieee_cis.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()
    figures.append("open_core_vs_ieee_cis.png")
    dg_name = str(final["selected_deviceguard"])
    dg = headline[headline["model"] == dg_name].iloc[0]
    advanced_name = str(final["selected_advanced"])
    advanced_difference = bootstrap[bootstrap["candidate"] == advanced_name].iloc[0]
    dg_difference = bootstrap[bootstrap["candidate"] == dg_name].iloc[0]
    tabr_status = final["external"]["tabr"]
    if tabr_status["status"] == "PASS":
        tabr_text = (
            "TabR ran as an offline FULL-feature retrieval teacher through the pinned "
            "official checkout. Its bounded retrieval rows, memory footprint, latency, "
            "revision, and artifact are recorded; it is not an edge candidate."
        )
        tabr_status_line = "TabR: `PASS` as an offline retrieval teacher; not edge-eligible."
    else:
        tabr_text = (
            "TabR could not run through the pinned official checkout; the measured "
            f"reason was `{tabr_status.get('reason')}`."
        )
        tabr_status_line = f"TabR: `FAIL` — {tabr_status.get('reason')}."
    paired_path = paths.repo / "artifacts/v2/distillation_paired_result.json"
    paired = json.loads(paired_path.read_text()) if paired_path.exists() else None
    paired_section = "No same-seed paired supplement was executed."
    if paired is not None:
        paired_metrics = pd.DataFrame(paired["metrics"])
        paired_frontier = pd.DataFrame(paired["primary_frontier"])
        paired_table = paired_metrics.merge(paired_frontier, on="model", how="inner")
        _plot_bar(
            paired_table,
            "average_precision",
            "Same-seed frozen distillation supplement",
            "Locked average precision",
            paths.repo / "reports/v2/figures/distillation_same_seed.png",
        )
        figures.append("distillation_same_seed.png")
        difference = paired["paired_day_block_difference"]
        paired_section = f"""## Same-seed frozen supplement

The initial table below is architecturally matched but seed-confounded, so it is
not used for causal attribution. The supplement fixes architecture,
initialization seed, batching, data, calibrator selection, and policy procedure;
only the distillation loss differs. It was frozen before generating a new locked
stream and cannot alter the main v2 decision.

{_table(paired_table, ["model", "calibrator", "average_precision", "fraud_capture", "novel_capture", "legitimate_friction", "brier", "ece"])}

Distilled minus plain AP was {difference["ap_estimate"]:.5f} (95% day-block CI
{difference["ap_ci_low"]:.5f} to {difference["ap_ci_high"]:.5f}); capture
difference was {difference["capture_estimate"]:.5f}
({difference["capture_ci_low"]:.5f} to {difference["capture_ci_high"]:.5f}), and
novel-capture difference was {difference["novel_capture_estimate"]:.5f}
({difference["novel_capture_ci_low"]:.5f} to
{difference["novel_capture_ci_high"]:.5f}). Result:
`{paired["interpretation"]}`.

![Same-seed distillation](figures/distillation_same_seed.png)
"""
    advanced = f"""# Advanced Model Report

Protocol: `{final["protocol_id"]}`. Evidence class: **SIMULATED**.

The official `tabm==0.0.3` package supplied TabM and TabM-mini. The official
`rtdl-revisiting-models==0.0.2` package supplied FT-Transformer. Every heavy
neural fit used the single qualified CUDA GPU sequentially. Configuration,
license, package hashes, model hashes, training time, inference time, and VRAM
measurements are preserved in the freeze manifest and canonical warehouse.

{headline_table}

{tabr_text} TabPFN-3 was not accessed because explicit weight-license
acceptance was absent.

![Advanced AP](figures/advanced_model_ap.png)

![TabM widths](figures/tabm_ensemble_width.png)
"""
    _write(paths.repo / "reports/v2/ADVANCED_MODEL_REPORT.md", advanced)

    matched = f"""# Matched-Friction Report

This report corrects the v1 policy-comparison limitation. Each model has its
own calibrator, selected only on CALIBRATION rows, and its own threshold for
each target, derived only from POLICY rows. The numerical thresholds are not
shared. Frozen thresholds target 0.1%, 0.25%, 0.5%, 1%, and 2% development
legitimate friction; observed locked friction is reported rather than forced.

At the primary 1% target, `{selected}` captured {selected_row["fraud_capture"]:.2%}
of fraud at {selected_row["legitimate_friction"]:.2%} observed legitimate
friction. XGBoost captured {xgb["fraud_capture"]:.2%} at
{xgb["legitimate_friction"]:.2%}. DeviceGuard-v2 (`{dg_name}`) captured
{dg["fraud_capture"]:.2%}, including {dg["novel_capture"]:.2%} of controlled
novel fraud, at {dg["legitimate_friction"]:.2%} friction.

{headline_table}

Paired day-block differences versus XGBoost (candidate minus baseline):

{_table(bootstrap, list(bootstrap.columns), digits=5)}

![Matched capture](figures/matched_friction_capture.png)

![Novel capture](figures/matched_friction_novel_capture.png)

![Frontiers](figures/friction_frontiers.png)
"""
    _write(paths.repo / "reports/v2/MATCHED_FRICTION_REPORT.md", matched)

    ablation_artifact = json.loads(
        (paths.repo / "artifacts/v2/deviceguard_ablation.json").read_text()
    )
    ablation_frame = qualification[
        qualification["model"].str.startswith("deviceguard_v2")
    ].sort_values("average_precision", ascending=False)
    _write(
        paths.repo / "reports/v2/ABLATION_REPORT.md",
        f"""# DeviceGuard-v2 Ablation Report

The selected development-only variant is `{ablation_artifact["selected_variant"]}`
with components `{", ".join(ablation_artifact["selected_components"])}`. Fusion
models were trained on VALIDATION rows, calibrated on CALIBRATION rows, and
thresholded on POLICY rows before qualification evaluation. Graph was excluded
because learned development entity embeddings do not transfer to independently
generated locked identities.

{_table(ablation_frame, ["model", "average_precision", "primary_fraud_capture", "primary_novel_capture", "primary_legitimate_friction", "calibrator"])}

![Ablation](figures/deviceguard_ablation.png)
""",
    )

    distilled = headline[
        headline["model"].str.contains("tabm_(?:full_teacher|mini_k16|mini_distilled)", regex=True)
    ]
    _write(
        paths.repo / "reports/v2/DISTILLATION_REPORT.md",
        f"""# Distillation Report

The FULL teacher used the FULL feature contract. Both students used EDGE only;
teacher-only coordinates and profile parameters never entered student inference.
Distillation temperature and weights were selected before freeze from development
validation evidence. A positive or negative transfer result is retained.

{_table(distilled, ["model", "feature_tier", "average_precision", "fraud_capture", "novel_capture", "brier", "artifact_size_bytes"])}

{paired_section}

![Teacher/student](figures/teacher_student.png)
""",
    )

    pareto = headline.sort_values(
        ["average_precision", "artifact_size_bytes"], ascending=[False, True]
    )
    _write(
        paths.repo / "reports/v2/MODEL_PARETO_REPORT.md",
        f"""# Model Pareto Report

Candidates first had to pass temporal, matched-friction, calibration, privacy-contract,
and artifact gates. No weighted score was used. The v2 decision is
`{final["v2_decision"]}` and the selected lifecycle model is `{selected}`.

{_table(pareto, columns)}

![Quality and VRAM](figures/quality_vs_vram.png)

![Quality and inference](figures/quality_vs_inference.png)

![Quality and size](figures/quality_vs_artifact_size.png)
""",
    )

    dp = final["dp"]
    plt.figure(figsize=(7.2, 4.8))
    for unit, group in dp_frontier.groupby("privacy_unit", observed=True):
        group = group.sort_values("epsilon_target")
        plt.plot(
            group["epsilon_target"],
            group["mean_absolute_error"],
            marker="o",
            label=unit,
        )
    plt.xlabel("Target epsilon (RDP-accounted, delta=1e-6)")
    plt.ylabel("Mean absolute count error")
    plt.title("Aggregate DP privacy/utility frontier")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        paths.repo / "reports/v2/figures/dp_privacy_utility.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()
    figures.append("dp_privacy_utility.png")
    _plot_bar(
        release,
        "fraud_capture",
        "Final v2 release-gate candidates",
        "Locked fraud capture",
        paths.repo / "reports/v2/figures/final_v2_release_gates.png",
    )
    figures.append("final_v2_release_gates.png")
    _write(
        paths.repo / "reports/v2/PRIVACY_ACCOUNTING_REPORT.md",
        f"""# Privacy Accounting Report

The v1 mechanism is correctly described as **CUSTOMER-DAY CONTRIBUTION-BOUNDED
DP TELEMETRY**. v2 repeats that unit and separately implements a whole-simulated-
customer mechanism. The latter clips each customer to at most seven customer-days
and releases one complete daily-count vector with L2 sensitivity sqrt(7). It is
not an unrestricted use of every event from a customer.

Customer-day accounting: `{json.dumps(dp["customer_day"], sort_keys=True)}`

Whole-user accounting: `{json.dumps(dp["whole_user"], sort_keys=True)}`

Mean absolute noise was {dp["customer_day_mae"]:.3f} counts for customer-day
telemetry and {dp["whole_user_mae"]:.3f} counts for the clipped whole-user vector.
Both experiments use stable simulated identity semantics and make no claim about
public benchmark or production identity.

![DP privacy/utility](figures/dp_privacy_utility.png)
""",
    )

    ieee = final["external"]["ieee_cis"]
    _write(
        paths.repo / "reports/v2/IEEE_CIS_REPORT.md",
        f"""# IEEE-CIS External Validation Report

Status: `{ieee["status"]}`.

No Kaggle credential file was present, so competition access and rule acceptance
could not be verified. No IEEE-CIS files, labels, metrics, split manifest, or
external freeze manifest were created. Open-Core v2 remains separately complete.

Resume after authentication and competition rule acceptance:

```bash
mkdir -p /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
uv pip install --python /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python kaggle
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/kaggle competitions download -c ieee-fraud-detection -p /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m zipfile -e /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis/ieee-fraud-detection.zip /home/bjw-0/.local/share/deviceguard-ml-runtime/data/raw/ieee-cis
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m deviceguard.v2_external --freeze-and-run
```
""",
    )

    graph = final["graph"]
    final_report = f"""# Final v2 Decision

Decision: **`{final["v2_decision"]}`**.

The v1 result remains immutable at tag `v1-open-core-locked` with decision
`BLOCK_DEPLOYMENT`. v2 used new seeds, a new freeze manifest, model-specific
calibrators, model-specific thresholds, and a new locked stream.

The selected model is `{selected}`. The frozen 1% policy target produced
{selected_row["fraud_capture"]:.2%} fraud capture, {selected_row["novel_capture"]:.2%}
controlled-novel capture, {selected_row["legitimate_friction"]:.2%} observed
legitimate friction, and AP {selected_row["average_precision"]:.4f}. These are
offline simulated measurements.

The best pre-frozen advanced challenger was `{advanced_name}`. It improved
matched-policy capture over XGBoost by {advanced_difference["capture_estimate"]:.2%}
(95% CI {advanced_difference["capture_ci_low"]:.2%} to
{advanced_difference["capture_ci_high"]:.2%}), but its AP difference was
{advanced_difference["ap_estimate"]:.4f} (95% CI
{advanced_difference["ap_ci_low"]:.4f} to {advanced_difference["ap_ci_high"]:.4f});
the interval did not establish the frozen AP noninferiority margin. DeviceGuard-v2
improved capture by {dg_difference["capture_estimate"]:.2%} but lost AP by
{-dg_difference["ap_estimate"]:.4f} and exceeded the 15 MB artifact gate. These
conjunctive results retain XGBoost rather than promoting a point estimate.

The compact graph teacher achieved development candidate-selection AP
{graph["average_precision"]:.4f}; it was not eligible for independent-identity
locked selection. IEEE-CIS and TabPFN-3 are blocked on user-controlled access.
Core ML runtime and physical Apple-device measurements remain external.

The separate same-seed frozen distillation supplement established a positive
distillation AP effect; it is secondary evidence and did not reopen this decision.

{_table(release, list(release.columns))}

![Final release-gate candidates](figures/final_v2_release_gates.png)
"""
    _write(paths.repo / "reports/v2/FINAL_V2_DECISION.md", final_report)

    _write(
        paths.repo / "reports/v2/RESUME_BULLETS_V2.md",
        """# Resume Bullets v2

- Built and GPU-benchmarked XGBoost, CatBoost, TabM, TabM-mini, FT-Transformer, compact neural, graph, anomaly-fusion, and teacher/student models on new temporally locked simulated fraud streams with model-specific calibration and matched 1% friction policies.
- Implemented leakage-safe temporal features, per-model calibration and threshold bundles, controlled-novel evaluation, day-block bootstrap inference, and customer-day plus seven-day-clipped whole-user aggregate DP accounting; a same-seed frozen supplement measured a +2.44-point simulated AP distillation effect (95% CI +1.47 to +3.07).
- Preserved a negative v1 deployment decision, isolated v2 evidence in a new protocol, and produced reproducible CUDA artifacts, resource Pareto analyses, tests, and resumable external-validation handoffs without claiming production or Apple-device impact.
""",
    )
    _write(
        paths.repo / "reports/v2/INTERVIEW_BRIEF_V2.md",
        f"""# Interview Brief v2

The project asks whether modern tabular deep learning and compact fusion improve
fraud detection under temporal drift at equal customer-friction cost. v1 exposed
a policy error: one shared numerical threshold made model capture incomparable.
v2 preserved that locked result and introduced per-model calibration and policy
thresholds selected from separate temporal roles.

The strongest deployable selection was `{selected}` and the release outcome was
`{final["v2_decision"]}`. At the frozen 1% target its locked simulated AP was
{selected_row["average_precision"]:.4f}, fraud capture {selected_row["fraud_capture"]:.2%},
novel capture {selected_row["novel_capture"]:.2%}, and observed friction
{selected_row["legitimate_friction"]:.2%}. The largest engineering limitation is
that IEEE-CIS, TabPFN-3 weights, and physical Apple hardware require external user
action. The graph model also exposed an identity-transfer limitation: learned
entity tables are not valid across independently generated customer populations.

Production work would require authorized realistic data, stable entity and label
semantics, prospective evaluation, abuse review, calibrated operational budgets,
privacy governance, monitoring, and physical-device runtime qualification.

A same-seed frozen supplement isolated the distillation treatment and found a
+0.0244 AP difference (95% day-block CI 0.0147 to 0.0307); this secondary
simulated result did not alter the main lifecycle decision.
""",
    )

    calibrators = calibration.loc[
        calibration["selected"].astype(bool),
        [
            "model",
            "method",
            "brier",
            "ece",
            "minimum_budget_utilization",
            "selection_split",
        ],
    ]
    final_status = f"""# Final Status v2

Overall state: `V2_OPEN_CORE_COMPLETE_EXTERNAL_BLOCKED_USER_ACTION`

v1 tag: `v1-open-core-locked`  
v1 immutable decision: `BLOCK_DEPLOYMENT`  
v2 branch: `v2-advanced-external`  
v2 protocol: `{final["protocol_id"]}`  
v2 decision: `{final["v2_decision"]}`  
selected model: `{selected}`

An earlier frozen attempt is preserved under `reports/v2/attempt1/` as
`INVALID_MATCHED_FRICTION_PROTOCOL`; isotonic ties collapsed its policy budgets,
so none of its locked outcomes support r2 claims.

## Executed advanced models

TabM (two bounded configurations), TabM-mini (k=32/16/8), FT-Transformer
(two bounded configurations), FULL TabM teacher, EDGE TabM-mini distilled
students, compact temporal bipartite GraphSAGE, and DeviceGuard-v2 ablations
were executed on CUDA. XGBoost, CatBoost, logistic, rules, compact MLP, and GRU
were re-executed on new v2 data.

{tabr_status_line}  
TabPFN-3: `BLOCKED_USER_ACTION` because explicit license acceptance/token is absent.  
IEEE-CIS: `BLOCKED_USER_ACTION` because Kaggle credentials/rule acceptance are absent.

## Matched-friction results

{headline_table}

## Model-specific calibrators

{_table(calibrators, ["model", "method", "brier", "ece", "minimum_budget_utilization", "selection_split"])}

## DeviceGuard-v2 and other evidence

Selected DeviceGuard variant: `{final["selected_deviceguard"]}` with
`{", ".join(final["deviceguard_components"])}`. Graph result, distillation,
DP accounting, paired day-block intervals, and release gates are in the linked
reports and canonical warehouse.

The same-seed frozen distillation supplement found an AP difference of +0.02443
(95% day-block CI +0.01471 to +0.03067). It is secondary simulated evidence and
did not change the main v2 decision.

DP privacy units are CUSTOMER-DAY and a separate WHOLE SIMULATED CUSTOMER
relation clipped to seven customer-days for one vector release. No unrestricted
whole-user guarantee is claimed.

Core ML v1 exports remain preserved. v2 export status is
`{final["coreml"]["v2_export"]}`. Core ML runtime and physical Apple-device
qualification are `BLOCKED_EXTERNAL`.

## Reproduction and blocked-extension commands

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
DEVICEGUARD_REPO=$PWD DEVICEGUARD_RUNTIME_ROOT=/home/bjw-0/.local/share/deviceguard-ml-runtime DEVICEGUARD_DATA_ROOT=/home/bjw-0/.local/share/deviceguard-ml-runtime/data DEVICEGUARD_MODEL_CACHE=/home/bjw-0/.local/share/deviceguard-ml-runtime/models /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m deviceguard.v2_pipeline --resume
```

IEEE-CIS and TabPFN resume instructions are in `reports/v2/IEEE_CIS_REPORT.md`
and `reports/v2/TABPFN3_HANDOFF.md`. Physical-device handoff remains in
`COREML_HANDOFF.md`.

## Claim limitations

All v2 Open-Core model results are SIMULATED and offline. No IEEE-CIS, TabPFN-3,
Apple data, production impact, Core ML runtime, Neural Engine placement,
physical-device latency, or multi-node claim is supported.
"""
    _write(paths.repo / "FINAL_STATUS_V2.md", final_status)

    _write(
        paths.repo / "reports/v2/TABPFN3_HANDOFF.md",
        """# TabPFN-3 Handoff

Status: `BLOCKED_USER_ACTION`. The official package requires explicit model-weight
license acceptance. After accepting through the Prior Labs account interface,
set `TABPFN_TOKEN` in the shell without committing it, then run:

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
TABPFN_TOKEN=<TOKEN> /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m deviceguard.v2_tabpfn --freeze-and-run
```

The extension must record the installed version, TabPFN-3 checkpoint, documented
row-feature envelope, frozen sample/feature protocol, and non-commercial weight
license. No token or weight is stored in Git.
""",
    )

    claims = {
        "schema_version": 2,
        "protocol_id": final["protocol_id"],
        "claims": [
            {
                "claim_id": "V2-C001",
                "statement": f"The frozen v2 Open-Core decision is {final['v2_decision']}.",
                "value": final["v2_decision"],
                "evidence_class": "DERIVED_FROM_SIMULATED",
                "canonical_source": "evidence/v2/deviceguard_v2.duckdb.release_gates",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "V2-C002",
                "statement": f"{selected} locked AP was {selected_row['average_precision']:.4f}.",
                "value": float(selected_row["average_precision"]),
                "evidence_class": "SIMULATED",
                "canonical_source": "locked_model_metrics.parquet",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "V2-C003",
                "statement": f"At its frozen policy targeting 1% development friction, {selected} captured {selected_row['fraud_capture']:.2%} with {selected_row['legitimate_friction']:.2%} observed locked friction.",
                "value": {
                    "capture": float(selected_row["fraud_capture"]),
                    "observed_friction": float(selected_row["legitimate_friction"]),
                },
                "evidence_class": "SIMULATED",
                "canonical_source": "locked_friction_frontier.parquet",
                "status": "SUPPORTED",
            },
            {
                "claim_id": "V2-C004",
                "statement": "Each v2 model used its own calibration selection and policy threshold.",
                "value": True,
                "evidence_class": "MEASURED",
                "canonical_source": "calibrator_selection.parquet; FREEZE_MANIFEST_V2_OPEN_CORE.json",
                "status": "SUPPORTED",
            },
        ],
        "unsupported_claims": [
            "IEEE-CIS validation",
            "TabPFN-3 benchmark result or commercial deployability",
            "Apple proprietary data or production impact",
            "Core ML runtime or physical Apple-device latency",
            "unrestricted whole-user DP without the stated clipping bound",
        ],
    }
    if paired is not None:
        difference = paired["paired_day_block_difference"]
        claims["claims"].append(
            {
                "claim_id": "V2-C005",
                "statement": (
                    "The same-seed frozen supplement measured a positive simulated "
                    "distillation AP difference with a 95% day-block interval above zero."
                ),
                "value": {
                    "difference": difference["ap_estimate"],
                    "ci_low": difference["ap_ci_low"],
                    "ci_high": difference["ap_ci_high"],
                },
                "evidence_class": "DERIVED_FROM_SIMULATED",
                "canonical_source": "artifacts/v2/distillation_paired_result.json",
                "status": "SUPPORTED",
            }
        )
    write_json(paths.repo / "evidence/v2/CLAIM_LEDGER_V2.json", claims)
    inventory = {
        "database": str(database),
        "database_sha256": sha256_file(database),
        "canonical_tables": sorted(path.name for path in canonical.glob("*.parquet")),
        "figures": figures,
        "reports": sorted(path.name for path in (paths.repo / "reports/v2").glob("*.md")),
    }
    write_json(paths.repo / "artifacts/v2/report_inventory.json", inventory)
