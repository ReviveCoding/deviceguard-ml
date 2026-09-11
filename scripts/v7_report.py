#!/usr/bin/env python3
"""Generate canonical V7 reports, Apple handoff, and state ledgers from sealed evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")


def load(relative: str) -> dict[str, Any]:
    return json.loads((REPO / relative).read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(relative: str, content: str) -> None:
    path = REPO / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n")


def dump(relative: str, value: Any) -> None:
    write(relative, json.dumps(value, indent=2, sort_keys=True))


def metric_table(results: dict[str, Any]) -> str:
    lines = [
        "| Model | AP | ROC-AUC | Brier | ECE | Capture | Friction | Review precision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in results.items():
        lines.append(
            f"| {name} | {row['average_precision']:.6f} | {row['roc_auc']:.6f} | "
            f"{row['brier']:.6f} | {row['ece']:.6f} | {row['fraud_capture']:.6f} | "
            f"{row['legitimate_friction']:.6f} | {row['review_precision']:.6f} |"
        )
    return "\n".join(lines)


def main() -> None:
    canonical = load("artifacts/v7/CANONICAL_RESULTS.json")
    compact = load("artifacts/v7/CALIBRATION_DEVELOPMENT.json")
    portable = load("artifacts/v7/COREML_XGBOOST_DEVELOPMENT.json")
    frontier = load("artifacts/v7/PRIVACY_UTILITY_FRONTIER.json")
    dp = load("evidence/v7/FLOWER_DP_EVIDENCE.json")
    secagg = load("evidence/v7/SECAGGPLUS_COMPLETION.json")
    joint = load("evidence/v7/DP_SECAGG_JOINT.json")
    external = load("external_validation/v7/EXTERNAL_VALIDATION.json")
    selection = load("external_validation/v7/DATASET_SELECTION.json")
    results = canonical["results"]
    raw = results["v6_compact_raw"]
    calibrated = results["v7_compact_calibrated"]
    xgb = results["v7_xgboost_coreml_compat_calibrated"]

    epsilons = sorted({(row["noise_multiplier"], row["epsilon"]) for row in frontier["rows"]})
    epsilon_text = ", ".join(
        f"noise={noise:g}: epsilon={epsilon:.6f}" for noise, epsilon in epsilons
    )
    table = metric_table(results)
    evidence_note = (
        "Evidence class: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. "
        "This is neither a virgin holdout nor prospective validation."
    )
    write(
        "reports/v7/EXECUTIVE_SUMMARY.md",
        f"""
# DeviceGuard-ML V7 executive summary

{evidence_note}

V7 closes calibration, static portability, formal synthetic-partition DP accounting,
actual Flower SecAgg+, their joint execution, and external public method validation.

{table}

Compact isotonic calibration changed Brier from {raw["brier"]:.6f} to
{calibrated["brier"]:.6f} and ECE from {raw["ece"]:.6f} to {calibrated["ece"]:.6f}.
The portable XGBoost candidate was selected before locked readout under the frozen
deployment rule. Core ML runtime remains `BLOCKED_EXTERNAL_MACOS_REQUIRED`.

Formal RDP results at delta 1e-5: {epsilon_text}. Actual SecAgg+ aggregation completed
in the qualification and all four matched secure runs. SecAgg+ itself supplies no epsilon.

External OpenML 42175 v1 used chronological validation; it is a separate
`EXTERNAL_PUBLIC_METHOD_VALIDATION`, not direct IEEE feature transfer.
""",
    )
    write(
        "reports/v7/CALIBRATION_REPORT.md",
        f"""
# Calibration closure

Identity, temperature, Platt, and isotonic candidates were fitted and selected only on
`CALIBRATION`. Isotonic won the frozen Brier/ECE hierarchy. The 1% legitimate-friction
threshold was then defined only on `POLICY` at {compact["threshold"]:.12g}.

On the canonical historical locked block, Brier changed from {raw["brier"]:.9f} to
{calibrated["brier"]:.9f}; ECE changed from {raw["ece"]:.9f} to
{calibrated["ece"]:.9f}. AP changed from {raw["average_precision"]:.9f} to
{calibrated["average_precision"]:.9f}; isotonic can change ranking through ties, so this
is reported descriptively and not as a discrimination-improvement claim.

Calibration slope/intercept changed from {raw["calibration_slope"]:.6f}/
{raw["calibration_intercept"]:.6f} to {calibrated["calibration_slope"]:.6f}/
{calibrated["calibration_intercept"]:.6f}. Reliability tables and block-bootstrap
intervals are sealed in `artifacts/v7/CANONICAL_RESULTS.json`.

{evidence_note}
""",
    )
    write(
        "reports/v7/COREML_XGBOOST_REPORT.md",
        f"""
# Core ML-compatible XGBoost candidate

`xgboost_coreml_compat_v7` is separately trained and is not the immutable V6 scientific
XGBoost model. Three configurations were frozen; validation selected trial
{portable["selected_trial"] + 1}. XGBoost {portable["versions"]["xgboost"]} and
coremltools {portable["versions"]["coremltools"]} produced an official
`ct.converters.xgboost.convert` artifact.

- Source JSON: {portable["source_model"]["bytes"]} bytes,
  SHA-256 `{portable["source_model"]["sha256"]}`.
- Core ML model: {portable["coreml"]["bytes"]} bytes, type
  `{portable["coreml"]["model_type"]}`, specification version
  {portable["coreml"]["specification_version"]}, SHA-256
  `{portable["coreml"]["sha256"]}`.
- Canonical calibrated AP/Brier/ECE: {xgb["average_precision"]:.6f} /
  {xgb["brier"]:.6f} / {xgb["ece"]:.6f}.

Static load and feature/output contract checks passed on Linux. Numerical Core ML
prediction remains `BLOCKED_EXTERNAL_MACOS_REQUIRED`.
""",
    )
    compact_deployment_row = (
        "| calibrated compact | 44,605 | governed V6 compact package + scalar contract | "
        f"{calibrated['average_precision']:.6f} | {calibrated['brier']:.6f} | "
        f"{calibrated['ece']:.6f} |"
    )
    xgb_deployment_row = (
        f"| XGBoost-compatible | {portable['source_model']['bytes']} | "
        f"{portable['coreml']['bytes']} | {xgb['average_precision']:.6f} | "
        f"{xgb['brier']:.6f} | {xgb['ece']:.6f} |"
    )
    write(
        "reports/v7/DEPLOYMENT_FRONTIER.md",
        f"""
# Deployment frontier

| Candidate | Source bytes | Static Core ML bytes | Canonical AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|
{compact_deployment_row}
{xgb_deployment_row}

The frozen pre-readout deployment rule selected
`{canonical["deployment_candidate_selected_before_readout"]}`. The compact option remains
far smaller. The isotonic mapping is kept as a separately governed scalar calibration and
policy contract; no cosmetic combined Core ML pipeline is fabricated.
""",
    )
    write(
        "reports/v7/FORMAL_DP_REPORT.md",
        """
# Formal differential privacy report

Flower 1.36.0 executed `DifferentialPrivacyClientSideFixedClipping(FedAvg)` with
`fixedclipping_mod`. The population and sample are both 20
`SYNTHETIC_CLIENT_PARTITIONS`, aggregation weight is exactly one per partition, five
releases were made, clipping norm is 1.0, neighboring relation is
`ADD_OR_REMOVE_ONE`, sampling is conservatively `NO_AMPLIFICATION`, and delta is 1e-5.

The exact serialized Gaussian event ledgers replay through Flower `RdpAccountant`:
{epsilon_text}. No epsilon is reported outside these assumptions.
""",
    )
    frontier_lines = [
        "| Design | Mode | Noise | Epsilon | AP | Brier | ECE | Worst client AP | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frontier["rows"]:
        frontier_lines.append(
            f"| {row['design']} | {row['mode']} | {row['noise_multiplier']:.1f} | "
            f"{row['epsilon']:.6f} | {row['global_AP']:.6f} | {row['Brier']:.6f} | "
            f"{row['ECE']:.6f} | {row['worst_supported_client_AP']:.6f} | "
            f"{row['wall_seconds']:.3f} |"
        )
    portfolio = frontier["portfolio"]
    write(
        "reports/v7/PRIVACY_UTILITY_FRONTIER.md",
        "# Privacy-utility frontier\n\n"
        + "\n".join(frontier_lines)
        + f"\n\nThe frozen epsilon<=10 portfolio rule selected `{portfolio['mode']}` / "
        f"`{portfolio['design']}` / noise {portfolio['noise_multiplier']:.1f}, with "
        f"epsilon {portfolio['epsilon']:.6f} and AP {portfolio['global_AP']:.6f}. "
        "This is a prespecified selection, not a post-result cherry-pick. Communication "
        "is the exact 24,000-byte serialized model-payload lower bound; Flower did not "
        "expose protocol/share wire-byte telemetry.\n",
    )
    qualification = secagg["qualification"]
    write(
        "reports/v7/SECAGGPLUS_REPORT.md",
        f"""
# SecAgg+ report

Actual Flower Simulation Engine execution completed setup, key sharing, masked vector
collection, unmasking, and aggregation. The five-client qualification recovered
`{qualification["aggregate"]}` against `{qualification["expected"]}` with maximum absolute
error {qualification["max_abs_error"]:.3g}. All four matched DeviceGuard secure runs
completed five rounds with zero failures.

Frozen DeviceGuard settings: 20 synthetic partitions, 15 shares, reconstruction threshold
11, dropout tolerance 3, clipping range 8, quantization range 4,194,304, modulus
4,294,967,296. SecAgg+ does not itself provide epsilon.
""",
    )
    comparison_lines = [
        "| Design | SecAgg/base wall ratio | Joint/DP wall ratio | DP epsilon | Joint epsilon |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in joint["comparisons"]:
        comparison_lines.append(
            f"| {row['design']} | {row['secagg_wall_overhead_ratio']:.4f} | "
            f"{row['joint_wall_overhead_ratio_over_dp']:.4f} | {row['dp_epsilon']:.6f} | "
            f"{row['joint_epsilon']:.6f} |"
        )
    write(
        "reports/v7/DP_SECAGG_JOINT_REPORT.md",
        "# Joint DP + SecAgg+\n\n"
        + "Matched baseline, DP-only, SecAgg+-only, and joint runs used the same initial "
        "state, 20 partitions, five rounds, full-population sampling, and local settings.\n\n"
        + "\n".join(comparison_lines)
        + "\n\nDP and joint epsilon are identical because secure aggregation does not alter the "
        "Gaussian DP event ledger. Utility, privacy, and systems costs are reported "
        "separately. Model payload bytes are measured; SecAgg protocol wire bytes were "
        "not exposed and are not invented.\n",
    )
    write(
        "reports/v7/FEDERATED_SYSTEMS_REPORT.md",
        """
# Federated systems report

Fourteen five-round Flower runs completed: two baselines, eight DP grid points, two
SecAgg+ points, and two joint DP+SecAgg+ points. Every run used 20 deterministic
`SYNTHETIC_CLIENT_PARTITIONS`; none represents people, phones, customers, or Apple devices.

Each run moved a measured lower bound of 24,000 serialized model-update bytes. Wall-clock
and matched ratios are reported in the joint and frontier reports. Flower Simulation
Engine did not expose complete protocol/share byte telemetry, so total wire communication
is explicitly unavailable rather than estimated as measured fact.
""",
    )
    ext_rows = {row["model"]: row for row in external["models"]}
    ext_table = metric_table({name: row["evaluation"] for name, row in ext_rows.items()})
    write(
        "reports/v7/EXTERNAL_VALIDATION_REPORT.md",
        f"""
# External public method validation

OpenML dataset {external["dataset"]["openml_id"]} version {external["dataset"]["version"]}
(`{selection["selected"]["name"]}`, license `{external["dataset"]["license"]}`) was selected
from metadata before downloading outcomes. Exact ARFF SHA-256:
`{external["dataset"]["sha256"]}` ({external["dataset"]["bytes"]} bytes). Provenance is the
Worldline/ULB European-card research dataset. The evaluation block has
{external["split"]["EVALUATION"]["rows"]} rows and
{external["split"]["EVALUATION"]["fraud_examples"]} fraud examples.

{ext_table}

Chronological `Time` splits were used. Calibration was selected only on the calibration
block and thresholds only on the policy block. The 500-replicate contiguous time-block
intervals are sealed with the results and are appropriately broad. This is
`EXTERNAL_PUBLIC_METHOD_VALIDATION`, not direct model transfer; anonymized PCA features
were never mapped to IEEE_EDGE semantics.
""",
    )
    blockers = """- `XCODE_COMPILE = BLOCKED_EXTERNAL`
- `COREML_RUNTIME = BLOCKED_EXTERNAL_MACOS_REQUIRED`
- `PHYSICAL_APPLE_DEVICE = BLOCKED_EXTERNAL`
- `NEURAL_ENGINE = BLOCKED_EXTERNAL`"""
    write(
        "reports/v7/APPLE_HANDOFF_REPORT.md",
        f"""
# Apple handoff report

The handoff contains contracts, static artifact hashes, Swift examples, an Xcode checklist,
and a physical-device benchmark plan. Linux static conversion is not runtime execution.

{blockers}
""",
    )
    write(
        "reports/v7/LIMITATIONS.md",
        f"""
# Limitations

- {evidence_note}
- Federated units are deterministic synthetic partitions, not natural persons or devices.
- DP is formal only for the exact full-population, no-amplification, uniform-aggregation,
  add/remove-one-partition ledger.
- SecAgg+ protects aggregation but supplies no epsilon.
- Total SecAgg wire bytes were unavailable from Flower telemetry; only model payload is exact.
- External evaluation contains only {external["split"]["EVALUATION"]["fraud_examples"]}
  fraud cases and uses anonymized PCA features.
- Core ML runtime and every Apple physical/runtime claim remain externally blocked.
""",
    )
    write(
        "reports/v7/RESUME_SAFE_BULLETS.md",
        f"""
# Wallet-resume-safe bullets

- Evidence: historical public IEEE-CIS prespecified reanalysis, not a new holdout.
- Compact calibration: Brier {raw["brier"]:.6f} -> {calibrated["brier"]:.6f}; ECE
  {raw["ece"]:.6f} -> {calibrated["ece"]:.6f}; isotonic selected on CALIBRATION only.
- Portable candidate: XGBoost 1.7.6 -> Core ML static artifact; runtime remains macOS-blocked.
- DP: Flower RDP, delta 1e-5, no amplification, full 20/20 uniform synthetic partitions;
  {epsilon_text}.
- SecAgg+: actual aggregate and all matched runs completed; it does not provide epsilon.
- External: OpenML 42175 v1, Public, SHA-256 `{external["dataset"]["sha256"]}`;
  chronological public-method validation, not direct transfer.
- Dashboard is read-only; consult `evidence/v7/DASHBOARD_RUNTIME_SMOKE.json` for runtime status.
""",
    )
    write(
        "reports/v7/INTERVIEW_STORY.md",
        """
# Interview story

V7 began by repairing a narrow historical verifier defect without changing a single V6
scientific artifact. It then treated calibration, portability, and privacy as separate
engineering contracts: calibrators were selected before locked readout; a distinct legacy-
converter XGBoost candidate was built; Flower DP accounting was replayed from exact events;
and SecAgg+ was proven by real Simulation Engine aggregation. A uniform-weight audit caught
and invalidated a first federated pass before evidence sealing. External validation tested
the methodology chronologically on a separately selected public fraud dataset. The result
is useful precisely because negative boundaries—especially Apple runtime and unavailable
wire-byte telemetry—remain explicit.
""",
    )
    write(
        "reports/v7/REPRODUCIBILITY_HANDOFF.md",
        """
# Reproducibility handoff

Start from `v6-wallet-edge-private-diagnostics-reproducibility-repaired`. Run V7 verification
with `PYTHONDONTWRITEBYTECODE=1` and `DEVICEGUARD_RUNTIME_ROOT` set to the shared runtime.
The evidence manifest separates repository files from externally stored data, models, and
runs. Re-run neither historical predictions nor models. The Flower app is under
`federated_v7/deviceguard_fl`; the external dataset is fixed as OpenML 42175 v1; the dashboard
is read-only. Apple runtime checks must be performed on macOS using the handoff checklist.
""",
    )

    apple_manifest = {
        "status": "STATIC_ONLY_LINUX",
        "coreml_runtime": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
        "artifacts": [
            {
                "name": "xgboost_coreml_compat_v7",
                "path": "artifacts/v7/coreml/xgboost_coreml_compat_v7.mlmodel",
                "sha256": portable["coreml"]["sha256"],
                "bytes": portable["coreml"]["bytes"],
                "feature_order": portable["coreml"]["inputs"],
                "outputs": portable["coreml"]["outputs"],
                "calibration": "separate CALIBRATION_CONTRACT.md isotonic mapping",
            },
            {
                "name": "compact_mlp_distilled_static_source",
                "path": "artifacts/v6/coreml/CompactMLP_FP16_iOS15.mlpackage",
                "calibration": "separate CALIBRATION_CONTRACT.md isotonic mapping",
                "historical_artifact_unchanged": True,
            },
        ],
    }
    dump("apple_handoff/v7/COREML_ARTIFACT_MANIFEST.json", apple_manifest)
    write(
        "apple_handoff/v7/README.md",
        """
# DeviceGuard V7 Apple handoff

Uncompiled integration examples accompany statically verified Linux artifacts. Apply the
scalar calibration and policy contract after the model score. Nothing here demonstrates
Core ML runtime, Xcode compilation, physical-device latency, or Neural Engine execution.
""",
    )
    write(
        "apple_handoff/v7/MODEL_CONTRACT.md",
        """
# Model contract

The XGBoost candidate accepts 14 scalar float inputs in the exact order recorded in
`COREML_ARTIFACT_MANIFEST.json` and returns label `fraud` plus `classProbability`.
The compact package consumes the immutable V6 14-feature vector contract. Missing values,
categorical encodings, and standardization must match the governed IEEE_EDGE preprocessing.
""",
    )
    write(
        "apple_handoff/v7/CALIBRATION_CONTRACT.md",
        f"""
# Calibration and policy contract

Both frozen candidates use separately serialized isotonic calibrators fitted only on
CALIBRATION. Apply the correct calibrator to the scalar fraud probability, then compare to:

- compact threshold: `{compact["threshold"]:.17g}`
- XGBoost threshold: `{portable["threshold"]:.17g}`

Do not interpolate or substitute one candidate's calibration contract for the other.
""",
    )
    write(
        "apple_handoff/v7/PRIVACY_CONTRACT.md",
        """
# Privacy contract

The model artifact itself supplies no differential privacy or secure aggregation. Formal
V7 DP applies only to five full-population releases over 20 synthetic partitions with
uniform FedAvg, norm-1 client clipping, Gaussian noise, no amplification, add/remove-one
neighboring, and delta 1e-5. SecAgg+ does not provide epsilon. Deployment with different
sampling, weighting, rounds, clipping, or population requires a new accountant analysis.
""",
    )
    write(
        "apple_handoff/v7/XCODE_VALIDATION_CHECKLIST.md",
        """
# Xcode validation checklist

- Confirm artifact SHA-256 and exact feature order.
- Compile `ModelRunner.swift` and `RiskDecisionExample.swift` in the target app.
- Execute fixed vectors and compare raw score, calibrated score, and decision with sealed fixtures.
- Test missing/non-finite input rejection and class-probability key handling.
- Record OS, hardware, Xcode, Core ML, compute-unit, latency, memory, and energy metadata.
- Do not mark runtime PASS until macOS/iOS evidence is sealed.
""",
    )
    write(
        "apple_handoff/v7/PHYSICAL_DEVICE_BENCHMARK_PLAN.md",
        """
# Physical-device benchmark plan

On an explicitly identified Apple device, warm up 100 predictions and measure at least
1,000 single-row and batched predictions using `.all`, `.cpuOnly`, and available compute-unit
settings. Record p50/p95/p99 latency, throughput, peak memory, energy instrumentation,
thermal state, OS/app build, numerical parity, and failure logs. Run airplane-mode and
background/foreground checks. Until executed, physical-device and Neural Engine status stay
`BLOCKED_EXTERNAL`.
""",
    )
    write(
        "apple_handoff/v7/ModelRunner.swift",
        """
import CoreML

enum ModelRunnerError: Error { case missingProbability }

struct ModelRunner {
    let model: MLModel

    func rawFraudProbability(_ input: MLFeatureProvider) throws -> Double {
        let output = try model.prediction(from: input)
        guard let probabilities = output.featureValue(for: "classProbability")?.dictionaryValue,
              let value = probabilities[1] as? NSNumber else {
            throw ModelRunnerError.missingProbability
        }
        return value.doubleValue
    }
}
""",
    )
    write(
        "apple_handoff/v7/RiskDecisionExample.swift",
        f"""
struct RiskDecision {{
    let calibratedProbability: Double
    let review: Bool
}}

// Replace this placeholder with the governed isotonic knot table exported from the
// candidate-specific calibration artifact and verify it against sealed fixtures.
func governedIsotonicCalibration(_ raw: Double) -> Double {{ raw }}

func xgboostDecision(rawProbability: Double) -> RiskDecision {{
    let calibrated = governedIsotonicCalibration(rawProbability)
    return RiskDecision(
        calibratedProbability: calibrated,
        review: calibrated >= {portable["threshold"]:.17g}
    )
}}
""",
    )

    claims = {
        "evidence_class": "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
        "supported": [
            {
                "claim": "CALIBRATION_SELECTED_ON_CALIBRATION_ONLY",
                "evidence": "artifacts/v7/CALIBRATION_DEVELOPMENT.json",
            },
            {
                "claim": "STATIC_COREML_XGBOOST_CONVERSION_PASS",
                "evidence": "artifacts/v7/COREML_XGBOOST_DEVELOPMENT.json",
            },
            {
                "claim": "FORMAL_RDP_EVENT_LEDGER_REPLAY_PASS",
                "evidence": "evidence/v7/FLOWER_DP_EVIDENCE.json",
            },
            {
                "claim": "ACTUAL_SECAGGPLUS_SIMULATION_COMPLETED",
                "evidence": "evidence/v7/SECAGGPLUS_COMPLETION.json",
            },
            {
                "claim": "EXTERNAL_PUBLIC_METHOD_VALIDATION",
                "evidence": "external_validation/v7/EXTERNAL_VALIDATION.json",
            },
        ],
        "prohibited": [
            "virgin holdout",
            "prospective validation",
            "untouched outcome",
            "Apple production validation",
            "Apple proprietary data",
            "Core ML runtime execution on Linux",
            "physical Apple-device performance",
            "synthetic partitions are users or devices",
            "SecAgg provides epsilon",
            "total communication bytes measured",
        ],
    }
    dump("evidence/v7/CLAIM_LEDGER_V7.json", claims)
    state = {
        "status": "CANONICAL_COMPLETE",
        "protocol_id": canonical["protocol_id"],
        "canonical_readout_count": 1,
        "deployment_candidate": canonical["deployment_candidate_selected_before_readout"],
        "scientific_parent": "0018ad2d329c9cb2d59b505af8128d5efda4834d",
        "reproducibility_parent": "89af8e90a8affcee0dcac5922b775e29f28060aa",
        "apple_runtime": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
    }
    dump("RUN_STATE_V7.json", state)
    ledger = [
        {"phase": "parent_repair", "status": "PASS_NO_SCIENTIFIC_CHANGE"},
        {"phase": "freeze_a", "status": "PASS"},
        {"phase": "calibration_development", "status": compact["status"]},
        {"phase": "coreml_xgboost", "status": portable["status"]},
        {"phase": "formal_dp", "status": dp["status"]},
        {"phase": "secaggplus", "status": secagg["status"]},
        {"phase": "joint_dp_secagg", "status": joint["status"]},
        {"phase": "external_validation", "status": external["status"]},
        {"phase": "canonical_readout", "status": canonical["status"]},
    ]
    write(
        "EXPERIMENT_LEDGER_V7.jsonl", "\n".join(json.dumps(row, sort_keys=True) for row in ledger)
    )
    write(
        "FINAL_STATUS_V7.md",
        f"""
# DeviceGuard-ML V7 canonical status

Canonical technical work is complete and awaiting canonical quality gates/tagging.

{table}

Formal DP: {epsilon_text}. Actual SecAgg+ and joint DP+SecAgg+ completed. External OpenML
42175 v1 validation completed. Dashboard and operational diagnostics are post-canonical.

{blockers}
""",
    )
    print(json.dumps({"status": "PASS_CANONICAL_REPORTS", "reports": 15}, indent=2))


if __name__ == "__main__":
    main()
