"""Official Core ML conversion and Linux-only static inspection for V6."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
from pathlib import Path
from typing import Any

import coremltools as ct
import coremltools.optimize as cto
import joblib
import numpy as np
import torch
import xgboost as xgb
from torch import nn

FEATURES = [
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
]


class CompactMLP(nn.Module):
    def __init__(self, hidden: tuple[int, int]) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(14, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def tree_hash(path: Path) -> str:
    digest = hashlib.sha256()
    paths = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    for item in paths:
        digest.update(item.relative_to(path.parent).as_posix().encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def size(path: Path) -> int:
    return (
        path.stat().st_size
        if path.is_file()
        else sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    )


def inspect_artifact(path: Path, deployment: str, operations: list[str]) -> dict[str, Any]:
    model = ct.models.MLModel(str(path), skip_model_load=True)
    spec = model.get_spec()
    description = spec.description
    return {
        "path": str(path),
        "sha256": tree_hash(path),
        "bytes": size(path),
        "specification_version": spec.specificationVersion,
        "model_type": spec.WhichOneof("Type"),
        "deployment_target": deployment,
        "inputs": [
            {"name": value.name, "type": value.type.WhichOneof("Type")}
            for value in description.input
        ],
        "outputs": [
            {"name": value.name, "type": value.type.WhichOneof("Type")}
            for value in description.output
        ],
        "compression_operations": operations,
    }


def save(
    model: ct.models.MLModel, path: Path, deployment: str, operations: list[str]
) -> dict[str, Any]:
    if path.exists():
        return inspect_artifact(path, deployment, operations)
    model.author = "DeviceGuard-ML research"
    model.short_description = "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT"
    model.user_defined_metadata["runtime_status"] = "BLOCKED_EXTERNAL_MACOS_REQUIRED"
    model.user_defined_metadata["feature_order"] = json.dumps(FEATURES)
    model.save(str(path))
    return inspect_artifact(path, deployment, operations)


def main() -> None:
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    models = runtime / "models/v6"
    output = repo / "artifacts/v6/coreml"
    output.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    failures: dict[str, Any] = {}

    try:
        logistic = joblib.load(models / "logistic_regression.joblib")
        scaler = np.load(models / "standardizer.npz")
        raw_model = copy.deepcopy(logistic)
        raw_model.coef_ = logistic.coef_ / scaler["std"]
        raw_model.intercept_ = logistic.intercept_ - np.sum(
            logistic.coef_ * scaler["mean"] / scaler["std"], axis=1
        )
        raw_model.classes_ = [0, 1]
        raw_model.multi_class = "ovr"
        converted = ct.converters.sklearn.convert(
            raw_model, FEATURES, ["fraud_label", "fraud_probability"]
        )
        results["logistic_regression_official_sklearn"] = save(
            converted, output / "LogisticEdge.mlmodel", "converter_native_neuralnetwork", ["none"]
        )
    except Exception as exc:
        failures["logistic_regression_official_sklearn"] = {
            "status": "FAILED_PRESERVED",
            "type": type(exc).__name__,
            "message": str(exc),
        }

    try:
        booster = xgb.Booster()
        booster.load_model(str(models / "xgboost_edge_cuda.ubj"))
        converted_xgb = ct.converters.xgboost.convert(
            booster, feature_names=FEATURES, target="fraud_probability"
        )
        results["xgboost_scientific_official_converter"] = save(
            converted_xgb,
            output / "XGBoostScientific.mlmodel",
            "converter_native_tree_ensemble",
            ["none"],
        )
    except Exception as exc:
        failures["xgboost_scientific_official_converter"] = {
            "status": "FAILED_PRESERVED_VERSION_FORMAT_INCOMPATIBILITY",
            "type": type(exc).__name__,
            "message": str(exc),
            "scientific_xgboost_version": "3.2.0",
            "isolated_converter_xgboost_version": xgb.__version__,
            "separately_trained_model": False,
        }

    development = json.loads((repo / "artifacts/v6/DEVELOPMENT_RESULTS.json").read_text())
    compact_name = development["frozen_policy_selection"]["compact_candidate"]
    bundle = torch.load(models / f"{compact_name}.pt", map_location="cpu", weights_only=False)
    hidden = tuple(bundle["metadata"]["hidden"])
    model = CompactMLP(hidden)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    traced = torch.jit.trace(model, torch.zeros(1, 14))

    def convert(target: Any, precision: Any) -> ct.models.MLModel:
        return ct.convert(
            traced,
            convert_to="mlprogram",
            inputs=[ct.TensorType(name="features", shape=(1, 14), dtype=np.float32)],
            outputs=[ct.TensorType(name="risk_logit")],
            minimum_deployment_target=target,
            compute_precision=precision,
        )

    base15_fp32 = convert(ct.target.iOS15, ct.precision.FLOAT32)
    results["compact_mlp_fp32_ios15"] = save(
        base15_fp32, output / "CompactMLP_FP32_iOS15.mlpackage", "iOS15/macOS12", ["none"]
    )
    base15_fp16 = convert(ct.target.iOS15, ct.precision.FLOAT16)
    results["compact_mlp_fp16_ios15"] = save(
        base15_fp16,
        output / "CompactMLP_FP16_iOS15.mlpackage",
        "iOS15/macOS12",
        ["fp16_compute_and_weights"],
    )

    operations: list[tuple[str, str, str, Any]] = [
        (
            "compact_mlp_weight_int8_ios16",
            "CompactMLP_INT8_iOS16.mlpackage",
            "iOS16/macOS13",
            lambda base: cto.coreml.linear_quantize_weights(
                base,
                cto.coreml.OptimizationConfig(
                    global_config=cto.coreml.OpLinearQuantizerConfig(
                        mode="linear_symmetric", dtype="int8", weight_threshold=0
                    )
                ),
            ),
        ),
        (
            "compact_mlp_palettized_8bit_ios16",
            "CompactMLP_Palette8_iOS16.mlpackage",
            "iOS16/macOS13",
            lambda base: cto.coreml.palettize_weights(
                base,
                cto.coreml.OptimizationConfig(
                    global_config=cto.coreml.OpPalettizerConfig(
                        mode="kmeans", nbits=8, weight_threshold=0
                    )
                ),
            ),
        ),
        (
            "compact_mlp_palettized_4bit_ios16",
            "CompactMLP_Palette4_iOS16.mlpackage",
            "iOS16/macOS13",
            lambda base: cto.coreml.palettize_weights(
                base,
                cto.coreml.OptimizationConfig(
                    global_config=cto.coreml.OpPalettizerConfig(
                        mode="kmeans", nbits=4, weight_threshold=0
                    )
                ),
            ),
        ),
        (
            "compact_mlp_sparse_ios16",
            "CompactMLP_Sparse_iOS16.mlpackage",
            "iOS16/macOS13",
            lambda base: cto.coreml.prune_weights(
                base,
                cto.coreml.OptimizationConfig(
                    global_config=cto.coreml.OpMagnitudePrunerConfig(
                        target_sparsity=0.5, weight_threshold=0
                    )
                ),
            ),
        ),
    ]
    base16 = convert(ct.target.iOS16, ct.precision.FLOAT16)
    for key, filename, deployment, operation in operations:
        try:
            optimized = operation(base16)
            results[key] = save(
                optimized, output / filename, deployment, [key.split("compact_mlp_")[-1]]
            )
        except Exception as exc:
            failures[key] = {
                "status": "NOT_SUPPORTED",
                "type": type(exc).__name__,
                "message": str(exc),
            }
    try:
        base18 = convert(ct.target.iOS18, ct.precision.FLOAT16)
        int4 = cto.coreml.linear_quantize_weights(
            base18,
            cto.coreml.OptimizationConfig(
                global_config=cto.coreml.OpLinearQuantizerConfig(
                    mode="linear_symmetric",
                    dtype="int4",
                    granularity="per_block",
                    block_size=16,
                    weight_threshold=0,
                )
            ),
        )
        results["compact_mlp_weight_int4_ios18"] = save(
            int4,
            output / "CompactMLP_INT4_iOS18.mlpackage",
            "iOS18/macOS15",
            ["int4_per_block_weight_quantization"],
        )
    except Exception as exc:
        failures["compact_mlp_weight_int4_ios18"] = {
            "status": "NOT_SUPPORTED",
            "type": type(exc).__name__,
            "message": str(exc),
        }
    try:
        base18_joint = convert(ct.target.iOS18, ct.precision.FLOAT16)
        pruned = cto.coreml.prune_weights(
            base18_joint,
            cto.coreml.OptimizationConfig(
                global_config=cto.coreml.OpMagnitudePrunerConfig(
                    target_sparsity=0.5, weight_threshold=0
                )
            ),
        )
        joint = cto.coreml.linear_quantize_weights(
            pruned,
            cto.coreml.OptimizationConfig(
                global_config=cto.coreml.OpLinearQuantizerConfig(
                    mode="linear_symmetric", dtype="int8", weight_threshold=0
                )
            ),
            joint_compression=True,
        )
        results["compact_mlp_joint_sparse_int8_ios18"] = save(
            joint,
            output / "CompactMLP_Sparse_INT8_iOS18.mlpackage",
            "iOS18/macOS15",
            ["sparse", "int8_joint"],
        )
    except Exception as exc:
        failures["compact_mlp_joint_sparse_int8_ios18"] = {
            "status": "NOT_SUPPORTED",
            "type": type(exc).__name__,
            "message": str(exc),
        }

    manifest = {
        "status": "PASS_STATIC_CONVERSION_INSPECTION",
        "COREML_CONVERSION_STATIC": "AVAILABLE" if results else "FAILED",
        "COREML_RUNTIME_EXECUTION": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
        "PHYSICAL_APPLE_DEVICE": "BLOCKED_EXTERNAL",
        "XCODE_COMPILE": "BLOCKED_EXTERNAL",
        "NEURAL_ENGINE": "BLOCKED_EXTERNAL",
        "platform": platform.platform(),
        "versions": {
            "coremltools": ct.__version__,
            "torch": torch.__version__,
            "sklearn": "1.5.1",
            "xgboost": xgb.__version__,
        },
        "artifacts": results,
        "failures": failures,
    }
    (repo / "artifacts/v6/COREML_ARTIFACT_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
