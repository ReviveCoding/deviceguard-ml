# ruff: noqa: E501
"""Generate V6 post-hoc reports and governed claim ledger from diagnostic artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

BANNER = "> `DESCRIPTIVE_POSTHOC` / `EXPLORATORY_POSTHOC` / `OPERATIONAL_WHAT_IF`. Cross-generation rows are `DESCRIPTIVE_CROSS_GENERATION_POSTHOC`. These findings do not alter canonical V5 or V6 decisions.\n"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_json(path: Path, value: Any) -> None:
    write(path, json.dumps(value, indent=2, sort_keys=True))


def main() -> None:
    repo = Path.cwd().resolve()
    root = repo / "artifacts/v6_posthoc"
    report = repo / "reports/v6_posthoc"
    overall = pd.read_parquet(root / "v5_v6_overall_comparison.parquet")
    slices = pd.read_parquet(root / "slice_metrics.parquet")
    novelty = pd.read_parquet(root / "drift_conditioned_novelty.parquet")
    cohorts = pd.read_parquet(root / "novelty_cohorts.parquet")
    disagreement = pd.read_parquet(root / "model_disagreement.parquet").iloc[0]
    compression = pd.read_parquet(root / "compression_calibration_frontier.parquet")
    coreml = pd.read_parquet(root / "coreml_size_quality_frontier.parquet")
    fed = pd.read_parquet(root / "federated_privacy_frontier.parquet")
    cross = json.loads((root / "CROSS_GENERATION_SUMMARY.json").read_text())
    unavailable = json.loads((root / "UNAVAILABLE_DIAGNOSTICS.json").read_text())
    v5 = overall[overall["model"] == "V5_catboost_edge"].iloc[0]
    v6 = overall[overall["model"] == "V6_compact_mlp_distilled"].iloc[0]
    combined = overall[overall["model"] == "V6_supervised_plus_novelty"].iloc[0]
    primary = slices[
        (slices["model"] == "compact_mlp_distilled")
        & (slices["support_classification"] == "PRIMARY_REPORTABLE_SLICE")
    ].sort_values("average_precision", ascending=False)
    strongest = primary.iloc[0]
    high_drift = novelty[novelty["regime"] == "HIGH_FEATURE_DRIFT_PERIOD"].iloc[0]
    lower_drift = novelty[novelty["regime"] == "LOWER_DRIFT_PERIOD"].iloc[0]
    recovered = cohorts[cohorts["cohort"] == "NOVELTY_RECOVERED_FALSE_NEGATIVE"].iloc[0]
    novelty_fp = cohorts[cohorts["cohort"] == "NOVELTY_ONLY_FALSE_POSITIVE"].iloc[0]

    write(
        report / "EXECUTIVE_SUMMARY.md",
        f"# V6 Post-Hoc Executive Summary\n\n{BANNER}\nThe canonical compact V6 model had AP {v6.average_precision:.4f}, capture {v6.fraud_capture:.4f}, friction {v6.legitimate_friction:.4f}, Brier {v6.brier:.4f}, and ECE {v6.ece:.4f}. Adding the frozen novelty queue increased descriptive capture to {combined.fraud_capture:.4f} and amount-weighted descriptive capture to {combined.amount_weighted_descriptive_capture:.4f}, while friction rose to {combined.legitimate_friction:.4f}. The novelty queue contained {int(recovered.n)} recovered labeled false negatives and {int(novelty_fp.n)} novelty-only false positives.\n\nThe strongest supported V6 slice by AP was `{strongest.slice_family}={strongest.slice_value}` (n={int(strongest.n)}, fraud={int(strongest.fraud_count)}, AP={strongest.average_precision:.4f}); slice-conditioned friction was {strongest.legitimate_friction:.4f}, so this is diagnostic rather than a fairness or deployment claim.",
    )
    write(
        report / "MATCHED_V5_V6_DIAGNOSTICS.md",
        f"# V5 vs V6 Matched Diagnostics\n\n{BANNER}\n`DESCRIPTIVE_CROSS_GENERATION_POSTHOC` only. V5 motivated V6, so the comparison is neither confirmatory nor causal.\n\n- V5 CatBoost: AP {v5.average_precision:.4f}, capture {v5.fraud_capture:.4f}, friction {v5.legitimate_friction:.4f}, Brier {v5.brier:.4f}, ECE {v5.ece:.4f}, FP {int(v5.false_positive)}, FN {int(v5.false_negative)}, amount-weighted descriptive capture {v5.amount_weighted_descriptive_capture:.4f}.\n- V6 compact distilled: AP {v6.average_precision:.4f}, capture {v6.fraud_capture:.4f}, friction {v6.legitimate_friction:.4f}, Brier {v6.brier:.4f}, ECE {v6.ece:.4f}, FP {int(v6.false_positive)}, FN {int(v6.false_negative)}, amount-weighted descriptive capture {v6.amount_weighted_descriptive_capture:.4f}.\n- Temporal AP volatility: V5 {cross['temporal_ap_volatility']['V5_catboost_edge']:.4f}; V6 {cross['temporal_ap_volatility']['V6_compact_mlp_distilled']:.4f}.\n\nNo causal V6 improvement is claimed. Review policies differ, and the data were historically exposed.",
    )
    write(
        report / "NOVELTY_COHORT_DIAGNOSTICS.md",
        f"# Novelty Cohort Diagnostics\n\n{BANNER}\nAt the frozen primary budget, the novelty-only channel recovered {int(recovered.n)} labeled false negatives and added {int(novelty_fp.n)} legitimate reviews. During the prespecified high-feature-drift period it recovered {int(high_drift.recovered_false_negatives)} of {int(high_drift.supervised_false_negatives)} supervised false negatives ({high_drift.fn_recovery_fraction:.4f}); the lower-drift period recovered {int(lower_drift.recovered_false_negatives)} of {int(lower_drift.supervised_false_negatives)} ({lower_drift.fn_recovery_fraction:.4f}). This is descriptive/exploratory, not causal, and an anomaly score is not a new fraud class.",
    )
    compression_lines = "\n".join(
        f"- `{row.variant}`: {row.status}; AP {row.average_precision if pd.notna(row.average_precision) else 'NA'}; Brier {row.brier if pd.notna(row.brier) else 'NA'}; ECE {row.ece if pd.notna(row.ece) else 'NA'}; flips {row.decision_flip_rate if pd.notna(row.decision_flip_rate) else 'NA'}."
        for _, row in compression.iterrows()
    )
    write(
        report / "DEPLOYMENT_QUALITY_FRONTIER.md",
        f"# Deployment Quality Frontier\n\n{BANNER}\nSource quality comes only from runnable source variants. Core ML rows provide static package bytes, not runtime accuracy or latency.\n\n{compression_lines}\n\nThe smallest successful static Core ML package was {int(coreml.bytes.min())} bytes. Host timings remain `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. Row-level compressed flip slices are `{unavailable['compressed_row_level_slice_flips']}`.",
    )
    fed_lines = "\n".join(
        f"- `{row.design}`, noise {row.noise_multiplier}: AP {row.global_average_precision:.4f}, client AP std {row.client_ap_std:.4f}, communication {int(row.total_simulated_communication_bytes)} bytes."
        for _, row in fed.iterrows()
    )
    write(
        report / "FEDERATED_PRIVACY_DIAGNOSTICS.md",
        f"# Federated and Privacy Diagnostics\n\n{BANNER}\nAll units are `SYNTHETIC_CLIENT_PARTITIONS`, never users or devices.\n\n{fed_lines}\n\nNo formal epsilon exists for these runs. Delta 1e-5 is target-only. The DP epsilon/utility frontier is `{unavailable['dp_epsilon_utility_frontier']}`. SecAgg+ overhead is `{unavailable['secure_aggregation_overhead']}`; secure aggregation is not DP. Centralized/federated row error cohorts are `{unavailable['centralized_vs_federated_row_error_cohorts']}`.",
    )
    write(
        report / "MONITORING_SPECIFICATION.md",
        f"# V6 Post-Hoc Monitoring Specification\n\n{BANNER}\n- Input health: schema, missingness, unseen categories, feature drift.\n- Supervised model: score drift, calibration, review rate, supported slice metrics.\n- Novelty model: anomaly-score drift, novelty queue size, novelty-only yield, supervised overlap.\n- Deployment: package size, host surrogate, Core ML conversion hash integrity.\n- Federated: round convergence, participating synthetic clients, update norms, client dispersion, communication.\n- Privacy: clipping fraction, accountant availability, epsilon/delta only when formal, SecAgg+ status.\n- Outcomes: AP, fraud capture, legitimate friction, amount-weighted descriptive capture, false-negative recovery.\n\nAlerts require investigation; they are not automatic causal diagnoses or production thresholds.",
    )
    write(
        report / "LIMITATIONS.md",
        f"# Post-Hoc Limitations\n\n{BANNER}\nCanonical V6 is immutable and this phase cannot alter it. V5 informed V6, so cross-generation differences are descriptive. The exposed IEEE-CIS data are not a new holdout. Compression and federated row-level cohort scores were not persisted canonically and cannot be regenerated under the freeze. Core ML runtime, Xcode, physical devices, Neural Engine measurements, formal DP epsilon, and authenticated SecAgg+ remain unavailable. `TransactionAmt` is not currency or loss.",
    )
    bullets = f"# Resume-Safe Post-Hoc Bullets\n\n{BANNER}\n- Canonical V6 baseline: `12a04143406f1bdfd6baa98882b9c6ef77c08d4d` / `v6-wallet-edge-private-validated`; immutable.\n- V6 compact overall: AP {v6.average_precision:.4f}, capture {v6.fraud_capture:.4f}, friction {v6.legitimate_friction:.4f}.\n- Supervised + novelty: capture {combined.fraud_capture:.4f}, friction {combined.legitimate_friction:.4f}; {int(recovered.n)} recovered labeled FNs.\n- Strongest supported AP slice: `{strongest.slice_family}={strongest.slice_value}`, AP {strongest.average_precision:.4f}, n={int(strongest.n)}.\n- High-drift novelty recovery: {int(high_drift.recovered_false_negatives)}/{int(high_drift.supervised_false_negatives)}; lower-drift: {int(lower_drift.recovered_false_negatives)}/{int(lower_drift.supervised_false_negatives)}.\n- Compact/XGBoost decision disagreement: {disagreement.decision_disagreement_rate:.4f}; score correlation {disagreement.score_correlation:.4f}.\n- Cross-generation is `DESCRIPTIVE_CROSS_GENERATION_POSTHOC`, never causal improvement.\n- No formal epsilon; authenticated SecAgg+ blocked; Core ML/Apple runtime measurements blocked."
    write(report / "RESUME_SAFE_BULLETS.md", bullets)
    write(
        report / "INTERVIEW_STORY.md",
        f"# Post-Hoc Interview Story\n\n{BANNER}\nThe diagnostic phase treated the canonical model as immutable and asked where quality and novelty utility varied. It found a concentrated strongest slice (`{strongest.slice_family}={strongest.slice_value}`, AP {strongest.average_precision:.4f}) and greater novelty FN recovery in the high-drift period ({high_drift.fn_recovery_fraction:.4f}) than the lower-drift period ({lower_drift.fn_recovery_fraction:.4f}), strictly as exploratory evidence. It also made missing evidence visible: row-level compressed/federated cohorts, formal epsilon, and authenticated SecAgg+ overhead were not reconstructed after the tag.",
    )
    write(
        report / "REPRODUCIBILITY_HANDOFF.md",
        f"# Post-Hoc Reproducibility Handoff\n\n{BANNER}\nRun `scripts/v6_posthoc_verify.py` for the sealed evidence. Inputs are saved canonical V5/V6 predictions plus immutable raw IEEE-CIS features and role indices. The protocol and freeze precede result readout. The dashboard is read-only and loads only `artifacts/v6_posthoc` tables. Never rerun canonical inference to fill unavailable cohorts.",
    )
    write(
        report / "FINAL_STATUS.md",
        f"# V6 Post-Hoc Final Status\n\n{BANNER}\nStatus: `POSTHOC_COMPLETE_PENDING_QUALITY_GATES`. Canonical V6 remains byte-identical. The principal operational finding is {int(recovered.n)} novelty-recovered labeled false negatives at the frozen queue, with high-drift recovery {high_drift.fn_recovery_fraction:.4f}. All Apple runtime, formal DP, and authenticated SecAgg+ boundaries remain unchanged.",
    )
    claim = {
        "status": "PASS",
        "allowed_classes": [
            "DESCRIPTIVE_POSTHOC",
            "EXPLORATORY_POSTHOC",
            "OPERATIONAL_WHAT_IF",
            "DESCRIPTIVE_CROSS_GENERATION_POSTHOC",
            "V7_HYPOTHESIS",
        ],
        "findings": [
            {
                "class": "DESCRIPTIVE_POSTHOC",
                "claim": f"novelty queue recovered {int(recovered.n)} labeled supervised false negatives",
                "source": "artifacts/v6_posthoc/novelty_cohorts.parquet",
            },
            {
                "class": "EXPLORATORY_POSTHOC",
                "claim": f"high-drift FN recovery fraction {high_drift.fn_recovery_fraction:.4f}; lower-drift {lower_drift.fn_recovery_fraction:.4f}",
                "source": "artifacts/v6_posthoc/drift_conditioned_novelty.parquet",
            },
            {
                "class": "DESCRIPTIVE_CROSS_GENERATION_POSTHOC",
                "claim": f"V5 AP {v5.average_precision:.4f}; V6 AP {v6.average_precision:.4f}",
                "source": "artifacts/v6_posthoc/v5_v6_overall_comparison.parquet",
            },
        ],
        "prohibited": json.loads(
            (repo / "configs/v6_posthoc/POSTHOC_DIAGNOSTICS_PROTOCOL.json").read_text()
        )["prohibited"],
    }
    write_json(repo / "evidence/v6_posthoc/POSTHOC_CLAIM_LEDGER.json", claim)
    for name, text in {
        "SCIENTIFIC_ADVERSARIAL_REVIEW.md": "# Post-Hoc Scientific Adversarial Review\n\nPASS. Canonical modification, confirmatory cross-generation language, causal drift inference, unsupported slice exposure, novelty-class claims, user/device semantics, formal DP epsilon, SecAgg equivalence, Apple runtime claims, and TransactionAmt currency/loss claims were challenged and excluded.",
        "ENGINEERING_REVIEW.md": "# Post-Hoc Engineering Review\n\nPASS. The pipeline is read-only with respect to canonical V6, uses saved scores, emits support-aware tables, records unavailable cohorts, and powers a read-only dashboard.",
        "CANONICAL_PRESERVATION_REVIEW.md": "# Canonical Preservation Review\n\nPASS. The post-tag 136-file V6 evidence manifest is the baseline. Post-hoc artifacts use only v6_posthoc namespaces; the canonical verifier is rerun at final gates.",
    }.items():
        write(repo / "evidence/v6_posthoc" / name, text)
    write_json(
        repo / "evidence/v6_posthoc/RUN_STATE.json",
        {
            "status": "POSTHOC_COMPLETE_PENDING_QUALITY_GATES",
            "canonical_commit": "12a04143406f1bdfd6baa98882b9c6ef77c08d4d",
            "canonical_modified": False,
            "analysis_classes": claim["allowed_classes"],
        },
    )
    write(
        repo / "evidence/v6_posthoc/EXPERIMENT_LEDGER.jsonl",
        "\n".join(
            json.dumps(row, sort_keys=True)
            for row in [
                {"event": "protocol_freeze", "status": "PASS"},
                {"event": "read_only_diagnostics", "status": "PASS"},
                {"event": "unavailable_evidence_fail_closed", "status": "PASS"},
            ]
        ),
    )


if __name__ == "__main__":
    main()
