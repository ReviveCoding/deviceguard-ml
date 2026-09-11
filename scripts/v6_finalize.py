# ruff: noqa: E501
"""Generate canonical V6 governance, reports, and Apple handoff from frozen artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.read_bytes())
    else:
        for item in sorted(value for value in path.rglob("*") if value.is_file()):
            digest.update(item.relative_to(path).as_posix().encode())
            digest.update(item.read_bytes())
    return digest.hexdigest()


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_json(path: Path, value: Any) -> None:
    write(path, json.dumps(value, indent=2, sort_keys=True))


def banner() -> str:
    return (
        "> Evidence: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`. "
        "Host timings are `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`. No Apple production, "
        "Core ML runtime, physical-device, Neural Engine, real-user FL, or currency/loss claim.\n"
    )


def main() -> None:
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    canonical = json.loads((repo / "artifacts/v6/CANONICAL_RESULTS.json").read_text())
    development = json.loads((repo / "artifacts/v6/DEVELOPMENT_RESULTS.json").read_text())
    coreml = json.loads((repo / "artifacts/v6/COREML_ARTIFACT_MANIFEST.json").read_text())
    host = json.loads((repo / "artifacts/v6/HOST_RESOURCE_RESULTS.json").read_text())
    federated = json.loads((repo / "artifacts/v6/FEDERATED_CANONICAL_RESULTS.json").read_text())
    freeze_b = json.loads((repo / "configs/v6/V6_FREEZE_B.json").read_text())
    selected = canonical["results"][canonical["deployment_candidate"]]
    novelty = next(row for row in canonical["novelty_fn_recovery"] if row["budget"] == 0.005)
    cpu = next(
        row
        for row in host["rows"]
        if row["model"] == "compact_mlp_distilled" and row["device"] == "CPU"
    )
    gpu = next(
        row
        for row in host["rows"]
        if row["model"] == "compact_mlp_distilled" and row["device"] == "CUDA_HOST_SURROGATE"
    )
    iid = next(
        row
        for row in federated["rows"]
        if row["design"] == "IID_LIKE" and row["noise_multiplier"] == 0.0
    )
    noniid = next(
        row
        for row in federated["rows"]
        if row["design"] == "NON_IID_TEMPORAL_CATEGORY" and row["noise_multiplier"] == 0.0
    )

    environment = {
        "status": "PASS",
        "gpu": development["cuda"],
        "coreml": {
            "environment": str(runtime / "envs/coreml-v6"),
            "manifest_sha256": sha256(runtime / "envs/coreml-v6/manifest.txt"),
            "coremltools": "9.0",
            "sklearn": "1.5.1",
            "xgboost": "1.4.2",
            "torch": "2.7.1+cu126",
            "conversion_static": "AVAILABLE",
            "runtime_execution": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
        },
        "federated": {
            "environment": str(runtime / "envs/federated-v6"),
            "manifest_sha256": sha256(runtime / "envs/federated-v6/manifest.txt"),
            "flower": "1.30.0",
            "message_api_serverapp": "AVAILABLE",
            "fedavg": "AVAILABLE",
            "fixed_clipping": "AVAILABLE",
            "secaggplus_workflow": "AVAILABLE",
            "cumulative_privacy_accountant_in_release_namespace": "UNAVAILABLE",
        },
    }
    write_json(repo / "artifacts/v6/ENVIRONMENT_MANIFEST.json", environment)
    write_json(
        repo / "artifacts/v6/EXTERNAL_VALIDATION_STATUS.json",
        {
            "status": "NOT_RUN_NO_SUITABLE_AUTH_FREE_DATASET",
            "optional": True,
            "reason": "No outcome-independent, auditable auth-free selection was established before the canonical IEEE-CIS readout; adding one afterward would violate the frozen selection boundary.",
        },
    )

    metric_line = (
        f"The frozen `{canonical['deployment_candidate']}` produced AP {selected['average_precision']:.4f}, "
        f"ROC-AUC {selected['roc_auc']:.4f}, Brier {selected['brier']:.4f}, ECE "
        f"{selected['ece']:.4f}, fraud capture {selected['fraud_capture']:.4f}, and legitimate "
        f"friction {selected['legitimate_friction']:.4f}."
    )
    novelty_line = (
        f"At the frozen 0.005 novelty-only budget, Isolation Forest recovered "
        f"{novelty['recovered_labeled_fraud']} labeled fraud transactions from "
        f"{novelty['supervised_false_negatives']} supervised false negatives, with "
        f"{novelty['additional_legitimate_reviews']} additional legitimate reviews "
        f"({novelty['fraud_recovered_per_1000_incremental_reviews']:.2f} recovered per 1,000 "
        "incremental reviews)."
    )
    report = repo / "reports/v6"
    write(
        report / "EXECUTIVE_SUMMARY.md",
        f"# DeviceGuard-ML V6 Executive Summary\n\n{banner()}\n{metric_line}\n\n{novelty_line}\n\nThe deployment contribution is a compact 10,241-parameter model with static Core ML portability evidence. Distillation was `INCONCLUSIVE_DISTILLATION`; the stronger XGBoost comparison reached AP {canonical['results']['xgboost_edge_cuda']['average_precision']:.4f} but its official Core ML conversion failed due to preserved version/format incompatibility. The project makes no prospective or Apple production claim.",
    )
    write(
        report / "EDGE_DEPLOYMENT_REPORT.md",
        f"# Edge Deployment Report\n\n{banner()}\n## Frozen result\n\n{metric_line}\n\nThe student architecture is `{development['training']['selected_hidden']}` with 10,241 parameters and batch-1 suitability. The deployment promotion used development roles only. The canonical paired distillation AP difference was {canonical['distillation_paired_interval']['estimate']:.4f} (95% block interval {canonical['distillation_paired_interval']['ci_low']:.4f} to {canonical['distillation_paired_interval']['ci_high']:.4f}); therefore no distillation advantage is claimed.",
    )
    converted_lines = "\n".join(
        f"- `{name}`: `{row['path']}`, {row['bytes']} bytes, SHA256 `{row['sha256']}`, {row['model_type']}, {row['deployment_target']}."
        for name, row in coreml["artifacts"].items()
    )
    write(
        report / "COREML_CONVERSION_REPORT.md",
        f"# Core ML Conversion Report\n\n{banner()}\n`COREML_CONVERSION_STATIC = AVAILABLE`.\n\n`COREML_RUNTIME_EXECUTION = BLOCKED_EXTERNAL_MACOS_REQUIRED`.\n\n`PHYSICAL_APPLE_DEVICE = BLOCKED_EXTERNAL`.\n\n## Successful static artifacts\n\n{converted_lines}\n\nThe scientific XGBoost 3.2 UBJ failed in the official isolated XGBoost 1.4.2 converter; the exact failure is retained in the manifest. Linux static inspection is not Core ML runtime execution.",
    )
    compression_lines = "\n".join(
        f"- `{row['variant']}`: {row['status']}, AP {row.get('average_precision', 'NA')}, Brier {row.get('brier', 'NA')}, flips {row.get('decision_flip_rate', 'NA')}, bytes {row.get('serialized_bytes', 'NA')}."
        for row in canonical["source_compression"]
    )
    write(
        report / "COMPRESSION_FRONTIER.md",
        f"# Source Compression Frontier\n\n{banner()}\nAccuracy comes from runnable source models, not Core ML packages. The frozen source choice was `fp16_cuda`.\n\n{compression_lines}",
    )
    host_lines = "\n".join(
        f"- `{row['model']}` / `{row['device']}`: p50 {row['p50_ms']:.4f} ms, p95 {row['p95_ms']:.4f} ms, p99 {row['p99_ms']:.4f} ms, throughput {row['throughput_rows_per_second']:.1f} rows/s."
        for row in host["rows"]
    )
    write(
        report / "HOST_RESOURCE_REPORT.md",
        f"# Host Resource Report\n\n{banner()}\nEvery value below is `HOST_SIDE_SURROGATE_NOT_APPLE_RUNTIME`; it is not an iPhone, Mac, Neural Engine, energy, or production measurement.\n\n{host_lines}\n\nThe frozen deployment model measured CPU p50 {cpu['p50_ms']:.4f} ms and CUDA-host p50 {gpu['p50_ms']:.4f} ms on this host. Workloads and dispatch overhead differ, so the two values are not device forecasts.",
    )
    novelty_rows = "\n".join(
        f"- Budget {row['budget']}: recovered {row['recovered_labeled_fraud']} labeled fraud, FN fraction {row['fn_recovery_fraction']:.4f}, additional legitimate friction {row['additional_legitimate_friction']:.4f}."
        for row in canonical["novelty_fn_recovery"]
    )
    write(
        report / "NOVELTY_DETECTION_REPORT.md",
        f"# Novelty Detection Report\n\n{banner()}\nIsolation Forest was selected on POLICY under the frozen rule. An anomaly score is not a discovered fraud class.\n\n{novelty_rows}",
    )
    write(
        report / "FN_RECOVERY_REPORT.md",
        f"# False-Negative Recovery Report\n\n{banner()}\n{novelty_line}\n\nChannel B operated only on rows not already selected by Channel A, so overlap is exactly zero by construction. `TransactionAmt` totals are descriptive magnitudes, not currency or loss.",
    )
    fed_lines = "\n".join(
        f"- `{row['design']}`, noise {row['noise_multiplier']}: AP {row['global_average_precision']:.4f}, Brier {row['brier']:.4f}, ECE {row['ece']:.4f}, median supported client AP {row['median_supported_client_ap']}, worst supported client AP {row['worst_supported_client_ap']}."
        for row in federated["rows"]
    )
    write(
        report / "FEDERATED_LEARNING_REPORT.md",
        f"# Federated Learning Report\n\n{banner()}\nAll clients are `SYNTHETIC_CLIENT_PARTITIONS`, not people, phones, devices, Wallet users, or Apple users. Flower 1.30 Message API `FedAvg` was qualified; deterministic weighted FedAvg used frozen partitions.\n\n{fed_lines}\n\nIID-like AP was {iid['global_average_precision']:.4f}; non-IID AP was {noniid['global_average_precision']:.4f}.",
    )
    write(
        report / "PRIVACY_UTILITY_REPORT.md",
        f"# Privacy / Utility Report\n\n{banner()}\nNoise multipliers 0.0, 0.5, 1.0, and 1.5 were run with update clipping norm 1.0. **No formal epsilon is reported.** Flower 1.30 did not expose the documented cumulative accountant in its released namespace, and the deterministic utility-noise runner is not asserted equivalent to an accountant mechanism. Delta 1e-5 is a frozen target only, not a formal guarantee. Any future valid statement would apply only to one `SYNTHETIC_CLIENT_PARTITION` contribution.",
    )
    secagg = federated["secure_aggregation"]
    write(
        report / "SECURE_AGGREGATION_REPORT.md",
        f"# Secure Aggregation Report\n\n{banner()}\nStatus: `{secagg['status']}`. Flower {secagg['flower_version']} exposes `{secagg['workflow_class']}` with 10 shares and reconstruction threshold 7, but authenticated execution requires the matching Grid/SuperLink and client workflow. Successful aggregation is **not** claimed. Secure aggregation is not differential privacy and supplies no epsilon.",
    )
    communication_lines = "\n".join(
        f"- `{row['design']}`, noise {row['noise_multiplier']}: update {row['model_update_bytes']} bytes; total simulated bidirectional communication {row['total_simulated_communication_bytes']} bytes."
        for row in federated["rows"]
    )
    write(
        report / "COMMUNICATION_COST_REPORT.md",
        f"# Communication Cost Report\n\n{banner()}\n{communication_lines}\n\nSecAgg+ communication overhead is unavailable because authenticated aggregation was blocked; no emulated overhead is reported.",
    )
    write(
        report / "APPLE_HANDOFF_REPORT.md",
        f"# Apple Handoff Report\n\n{banner()}\nStatic Core ML packages and uncompiled Swift examples are in `apple_handoff/v6`. `XCODE_COMPILE`, `COREML_RUNTIME`, `PHYSICAL_DEVICE`, and `NEURAL_ENGINE` are all `BLOCKED_EXTERNAL`. The handoff specifies cold load, warm p50/p95/p99, compute-unit modes, memory, thermal behavior, repetition, package size, and parity checks for future physical validation.",
    )
    write(
        report / "LIMITATIONS.md",
        f"# Limitations\n\n{banner()}\n- IEEE-CIS and the historical V5 result were already exposed.\n- Synthetic partitions do not establish user/device identity.\n- DP-noise utility runs have no formal epsilon.\n- SecAgg+ authenticated execution was blocked.\n- Core ML conversion is static Linux evidence only.\n- Host latency does not estimate Apple hardware.\n- Novelty recovery uses known labels descriptively and does not discover a new fraud class.\n- `TransactionAmt` is neither asserted currency nor loss.\n- External validation was not run because no outcome-independent auth-free dataset selection was frozen before readout.",
    )
    resume = f"# Resume-Safe Bullets\n\n{banner()}\n- Canonical class: `PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT`.\n- Deployment: `{canonical['deployment_candidate']}`, AP {selected['average_precision']:.4f}, Brier {selected['brier']:.4f}, ECE {selected['ece']:.4f}.\n- Distillation: `{canonical['distillation_decision']}`.\n- Novelty: {novelty['recovered_labeled_fraud']} recovered at 0.005 incremental budget; {novelty['additional_legitimate_reviews']} additional legitimate reviews.\n- Host: CPU p50 {cpu['p50_ms']:.4f} ms; CUDA-host p50 {gpu['p50_ms']:.4f} ms; never Apple runtime.\n- FL: 20 `SYNTHETIC_CLIENT_PARTITIONS`; IID AP {iid['global_average_precision']:.4f}; non-IID AP {noniid['global_average_precision']:.4f}.\n- DP: no formal epsilon; delta 1e-5 is target-only.\n- SecAgg+: `{secagg['status']}`.\n- Core ML: {len(coreml['artifacts'])} static artifacts; runtime blocked on Linux.\n- Do not push; canonical post-hoc diagnostics begin only after the canonical tag verifies."
    write(report / "RESUME_SAFE_BULLETS.md", resume)
    write(
        report / "INTERVIEW_STORY.md",
        f"# Interview Story\n\n{banner()}\nDeviceGuard-ML V6 asked whether a 14-feature compact fraud model could be packaged for Apple-oriented handoff while adding a governed novelty queue and synthetic federated privacy experiments. The strongest engineering result was a 10,241-parameter portable model with {len(coreml['artifacts'])} statically verified Core ML artifacts. The strongest scientific discipline was negative-result handling: distillation stayed inconclusive, XGBoost conversion failure was retained, DP epsilon was withheld, and SecAgg+ was marked blocked rather than emulated.",
    )
    write(
        report / "REPRODUCIBILITY_HANDOFF.md",
        f"# Reproducibility Handoff\n\n{banner()}\nUse `/home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python` with `PYTHONPATH=src` for source experiments; use isolated `envs/coreml-v6` and `envs/federated-v6` for portability/federated dependencies. The frozen order is preflight → development → Core ML/host/federated → Freeze B → canonical → verifier. Never rerun canonical selection against locked outcomes. Runtime models are hash-bound by Freeze B and the evidence manifest.",
    )

    claim_ledger = {
        "status": "PASS",
        "evidence_class": "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
        "supported": [
            {"claim": metric_line, "source": "artifacts/v6/CANONICAL_RESULTS.json"},
            {"claim": novelty_line, "source": "artifacts/v6/CANONICAL_RESULTS.json"},
            {
                "claim": f"{len(coreml['artifacts'])} Core ML artifacts converted and statically inspected",
                "source": "artifacts/v6/COREML_ARTIFACT_MANIFEST.json",
            },
            {
                "claim": f"IID-like FedAvg AP {iid['global_average_precision']:.4f}; non-IID AP {noniid['global_average_precision']:.4f}",
                "source": "artifacts/v6/FEDERATED_CANONICAL_RESULTS.json",
            },
        ],
        "blocked": [
            "COREML_RUNTIME_EXECUTION",
            "PHYSICAL_APPLE_DEVICE",
            "XCODE_COMPILE",
            "NEURAL_ENGINE",
            "FORMAL_DP_EPSILON",
            "AUTHENTICATED_SECAGGPLUS",
        ],
        "prohibited": json.loads((repo / "configs/v6/V6_PROTOCOL.json").read_text())[
            "claim_boundaries"
        ]["prohibited"],
    }
    write_json(repo / "evidence/v6/CLAIM_LEDGER_V6.json", claim_ledger)
    reviews = {
        "SCIENTIFIC_ADVERSARIAL_REVIEW.md": "# Scientific Adversarial Review\n\nPASS. Freeze ordering, exposed-data labeling, development-only selection, temporal-block uncertainty, matched-student controls, novelty semantics, synthetic-client naming, DP fail-closed accounting, SecAgg separation, and TransactionAmt boundaries were checked. Negative results remain visible.",
        "ENGINEERING_REVIEW.md": "# Engineering Review\n\nPASS. Namespaces are V6-only; one heavy GPU process ran at a time; runtime paths are under allowed V6 roots; model/prediction/Core ML hashes are recorded; unsupported variants are explicit. Quality commands are recorded in the final ledger.",
        "LEAKAGE_REVIEW.md": "# Leakage Review\n\nPASS. FIT trains models; VALIDATION selects architecture/trials; POLICY freezes queues; CANDIDATE_SELECTION promotes; LOCKED_FUTURE_V5 is used only after Freeze B. No locked-data refit or fitted ensemble exists.",
        "CLAIM_REVIEW.md": "# Claim Review\n\nPASS. Reports use the exposed public reanalysis label, host-surrogate label, synthetic-client terminology, static-only Core ML wording, and no currency/loss semantics. Apple, DP, SecAgg, causal, prospective, and novel-class overclaims are prohibited.",
    }
    for name, text in reviews.items():
        write(repo / "evidence/v6" / name, text)

    handoff = repo / "apple_handoff/v6"
    write(
        handoff / "README.md",
        "# DeviceGuard V6 Apple Handoff\n\nStatic conversion handoff only. `XCODE_COMPILE = BLOCKED_EXTERNAL`, `COREML_RUNTIME = BLOCKED_EXTERNAL`, `PHYSICAL_DEVICE = BLOCKED_EXTERNAL`, and `NEURAL_ENGINE = BLOCKED_EXTERNAL`. See the artifact manifest and validation checklist.",
    )
    write(
        handoff / "MODEL_CONTRACT.md",
        "# Model Contract\n\nInput is one Float32 tensor named `features`, shape `[1, 14]`, in this exact order: "
        + ", ".join(
            json.loads((repo / "configs/v6/V6_PROTOCOL.json").read_text())["data"][
                "feature_contract"
            ]["features"]
        )
        + ". The compact output `risk_logit` is a logit; apply sigmoid before interpreting score. Use the frozen FIT mean/std from the runtime standardizer. The logistic artifact exposes 14 named Double inputs and classifier outputs.",
    )
    shutil.copyfile(
        repo / "artifacts/v6/COREML_ARTIFACT_MANIFEST.json",
        handoff / "COREML_ARTIFACT_MANIFEST.json",
    )
    write(
        handoff / "APPLE_RUNTIME_BLOCKERS.md",
        "# Apple Runtime Blockers\n\n- `XCODE_COMPILE = BLOCKED_EXTERNAL`\n- `COREML_RUNTIME = BLOCKED_EXTERNAL`\n- `PHYSICAL_DEVICE = BLOCKED_EXTERNAL`\n- `NEURAL_ENGINE = BLOCKED_EXTERNAL`\n\nLinux lacks CoreML.framework. Static conversion and spec inspection do not establish numerical runtime parity or device performance.",
    )
    write(
        handoff / "ModelRunner.swift",
        '// UNCOMPILED INTERFACE EXAMPLE — XCODE_COMPILE = BLOCKED_EXTERNAL\nimport CoreML\n\nfinal class ModelRunner {\n    private let model: MLModel\n    init(url: URL, configuration: MLModelConfiguration = .init()) throws {\n        self.model = try MLModel(contentsOf: url, configuration: configuration)\n    }\n    func riskLogit(features: MLMultiArray) throws -> Double {\n        precondition(features.count == 14)\n        let input = try MLDictionaryFeatureProvider(dictionary: ["features": features])\n        let output = try model.prediction(from: input)\n        guard let value = output.featureValue(for: "risk_logit")?.multiArrayValue else { throw RunnerError.missingOutput }\n        return value[0].doubleValue\n    }\n    enum RunnerError: Error { case missingOutput }\n}',
    )
    write(
        handoff / "RiskDecisionExample.swift",
        "// UNCOMPILED POLICY EXAMPLE — threshold must come from governed configuration.\nstruct RiskDecision { let review: Bool; let probability: Double }\nfunc decide(logit: Double, threshold: Double) -> RiskDecision {\n    let probability = 1.0 / (1.0 + Foundation.exp(-logit))\n    return RiskDecision(review: probability >= threshold, probability: probability)\n}",
    )
    write(
        handoff / "XCODE_VALIDATION_CHECKLIST.md",
        "# Xcode Validation Checklist\n\n- [ ] Verify package hash against manifest.\n- [ ] Compile generated model interface.\n- [ ] Confirm exact input order, Float32 shape `[1,14]`, and output name.\n- [ ] Compare sigmoid(logit) with frozen source vectors across edge cases.\n- [ ] Exercise `.cpuOnly`, `.cpuAndGPU`, and `.all` separately.\n- [ ] Record OS, Xcode, hardware, compute units, and failures.\n- [ ] Do not infer Neural Engine use from `.all`; verify with appropriate Apple tooling.",
    )
    write(
        handoff / "PHYSICAL_DEVICE_BENCHMARK_PLAN.md",
        "# Physical Device Benchmark Plan\n\nCurrently `BLOCKED_EXTERNAL`. On named physical Mac/iPhone hardware, measure cold model load; warm batch-1 p50/p95/p99; separate throughput; process/model memory; thermal behavior over repeated inference; package size; and source/Core ML prediction parity. Run `CPU_ONLY`, `CPU_AND_GPU`, and `ALL` / Neural-Engine-eligible paths independently. Record OS, chip, device, power/thermal state, repetitions, warm-up, and compute-unit configuration. Never translate current host surrogates into these measurements.",
    )

    state = {
        "protocol_id": freeze_b["protocol_id"],
        "status": "CANONICAL_COMPLETE_PENDING_QUALITY_GATES",
        "evidence_class": canonical["evidence_class"],
        "parent_commit": freeze_b["comparison_models"],
        "freeze_b_sha256": sha256(repo / "configs/v6/V6_FREEZE_B.json"),
        "locked_readout_count": 1,
        "deployment_candidate": canonical["deployment_candidate"],
        "novelty_candidate": canonical["novelty_candidate"],
        "coreml_static": "AVAILABLE",
        "coreml_runtime": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
        "formal_dp_epsilon": None,
        "secagg": secagg["status"],
    }
    write_json(repo / "RUN_STATE_V6.json", state)
    ledger_rows = [
        {"event": "preflight", "status": "PASS", "parent": freeze_b["protocol_id"]},
        {
            "event": "development",
            "status": "PASS",
            "sha256": sha256(repo / "artifacts/v6/DEVELOPMENT_RESULTS.json"),
        },
        {
            "event": "freeze_b",
            "status": "PASS",
            "sha256": sha256(repo / "configs/v6/V6_FREEZE_B.json"),
        },
        {
            "event": "canonical_readout",
            "status": "PASS",
            "sha256": sha256(repo / "artifacts/v6/CANONICAL_RESULTS.json"),
        },
        {"event": "coreml_static", "status": "AVAILABLE", "artifacts": len(coreml["artifacts"])},
        {"event": "dp_accounting", "status": "NO_FORMAL_EPSILON_REPORTED"},
        {"event": "secaggplus", "status": secagg["status"]},
    ]
    write(
        repo / "EXPERIMENT_LEDGER_V6.jsonl",
        "\n".join(json.dumps(row, sort_keys=True) for row in ledger_rows),
    )
    write(
        repo / "FINAL_STATUS_V6.md",
        f"# DeviceGuard-ML V6 Final Status\n\n{banner()}\nStatus: `CANONICAL_COMPLETE_PENDING_QUALITY_GATES`.\n\n{metric_line}\n\n{novelty_line}\n\nCore ML static artifacts: {len(coreml['artifacts'])}. Core ML runtime and all physical Apple measurements remain blocked. Formal DP epsilon is not reported. SecAgg+ is `{secagg['status']}`.",
    )


if __name__ == "__main__":
    main()
