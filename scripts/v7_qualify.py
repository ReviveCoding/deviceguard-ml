"""Qualify isolated V7 Flower, Core ML converter, and OpenML environments."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
from pathlib import Path
from typing import Any


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flower(runtime: Path) -> dict[str, Any]:
    import flwr
    from flwr.client.mod import secaggplus_mod
    from flwr.clientapp.mod import fixedclipping_mod
    from flwr.server.workflow import SecAggPlusWorkflow
    from flwr.serverapp import (
        GaussianPrivacyEvent,
        NeighboringRelation,
        PrivacyConfig,
        RdpAccountant,
        SamplingMethod,
        ServerApp,
    )
    from flwr.serverapp.strategy import DifferentialPrivacyClientSideFixedClipping, FedAvg
    from flwr.simulation import run_simulation

    config = PrivacyConfig(
        target_delta=1e-5,
        population_size=20,
        neighboring_relation=NeighboringRelation.ADD_OR_REMOVE_ONE,
        sampling_method=SamplingMethod.NO_AMPLIFICATION,
    )
    accountant = RdpAccountant(config)
    event = GaussianPrivacyEvent(noise_multiplier=1.0, sample_size=20, population_size=20)
    accountant.compose(event, count=5)
    strategy = DifferentialPrivacyClientSideFixedClipping(
        FedAvg(
            fraction_train=1.0,
            min_train_nodes=20,
            min_available_nodes=20,
            weighted_by_key="num-examples",
        ),
        noise_multiplier=1.0,
        clipping_norm=1.0,
        num_sampled_clients=20,
        accountant=RdpAccountant(config),
    )
    secagg = json.loads((runtime / "runs/v7/secagg_qualification.json").read_text())
    if secagg["status"] != "PASS_SECAGGPLUS_AGGREGATE_COMPLETED":
        raise RuntimeError("SecAgg+ qualification did not complete")
    result = {
        "status": "PASS",
        "python": platform.python_version(),
        "flwr_version": flwr.__version__,
        "FLOWER_RDP_ACCOUNTANT": "AVAILABLE",
        "FLOWER_DP_FIXED_CLIPPING": "AVAILABLE",
        "FLOWER_SECAGGPLUS": "AVAILABLE_AND_EXECUTED",
        "FLOWER_SIMULATION_ENGINE": "AVAILABLE_AND_EXECUTED",
        "signatures": {
            "PrivacyConfig": str(inspect.signature(PrivacyConfig)),
            "RdpAccountant": str(inspect.signature(RdpAccountant)),
            "GaussianPrivacyEvent": str(inspect.signature(GaussianPrivacyEvent)),
            "DifferentialPrivacyClientSideFixedClipping": str(
                inspect.signature(DifferentialPrivacyClientSideFixedClipping)
            ),
            "fixedclipping_mod": str(inspect.signature(fixedclipping_mod)),
            "SecAggPlusWorkflow": str(inspect.signature(SecAggPlusWorkflow)),
            "secaggplus_mod": str(inspect.signature(secaggplus_mod)),
            "run_simulation": str(inspect.signature(run_simulation)),
            "ServerApp": str(inspect.signature(ServerApp)),
        },
        "sampling_methods": [item.name for item in SamplingMethod],
        "neighboring_relations": [item.name for item in NeighboringRelation],
        "accountant_smoke": {
            "config": {
                "target_delta": 1e-5,
                "population_size": 20,
                "neighboring_relation": "ADD_OR_REMOVE_ONE",
                "sampling_method": "NO_AMPLIFICATION",
            },
            "event": {
                "noise_multiplier": 1.0,
                "sample_size": 20,
                "population_size": 20,
                "count": 5,
            },
            "epsilon": accountant.get_epsilon(1e-5),
            "state": accountant.state_dict(),
        },
        "strategy_class": type(strategy).__name__,
        "secagg_execution": secagg,
    }
    write(runtime / "runs/v7/flower_qualification.json", result)
    return result


def coreml(runtime: Path) -> dict[str, Any]:
    import coremltools as ct
    import numpy as np
    import xgboost as xgb

    rng = np.random.default_rng(20260911)
    features = rng.normal(size=(256, 4)).astype(np.float32)
    labels = (features[:, 0] + features[:, 1] > 0).astype(np.int32)
    model = xgb.XGBClassifier(
        n_estimators=8,
        max_depth=2,
        learning_rate=0.2,
        tree_method="hist",
        random_state=20260911,
        n_jobs=2,
    ).fit(features, labels)
    converted = ct.converters.xgboost.convert(
        model,
        feature_names=[f"feature_{index}" for index in range(4)],
        target="fraud",
        mode="classifier",
        class_labels=[0, 1],
    )
    path = runtime / "runs/v7/coreml_xgb_qualification.mlmodel"
    path.parent.mkdir(parents=True, exist_ok=True)
    converted.save(str(path))
    loaded = ct.models.MLModel(str(path), skip_model_load=True)
    spec = loaded.get_spec()
    result = {
        "status": "PASS_STATIC_CONVERSION",
        "python": platform.python_version(),
        "coremltools_version": ct.__version__,
        "xgboost_version": xgb.__version__,
        "converter": "ct.converters.xgboost.convert",
        "artifact": str(path),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "model_type": spec.WhichOneof("Type"),
        "specification_version": spec.specificationVersion,
        "inputs": [item.name for item in spec.description.input],
        "outputs": [item.name for item in spec.description.output],
        "COREML_RUNTIME_EXECUTION": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
    }
    write(runtime / "runs/v7/coreml_qualification.json", result)
    return result


def openml_mode(runtime: Path) -> dict[str, Any]:
    import openml

    dataset = openml.datasets.get_dataset(1597, download_data=False, download_qualities=False)
    result = {
        "status": "PASS_ANONYMOUS_METADATA_API",
        "python": platform.python_version(),
        "openml_version": openml.__version__,
        "probe_dataset_id": dataset.dataset_id,
        "probe_name": dataset.name,
        "probe_version": dataset.version,
        "probe_default_target": dataset.default_target_attribute,
        "probe_download_url": dataset.url,
    }
    write(runtime / "runs/v7/openml_qualification.json", result)
    return result


def aggregate(repo: Path, runtime: Path) -> dict[str, Any]:
    names = ("flower_qualification", "coreml_qualification", "openml_qualification")
    results = {name: json.loads((runtime / f"runs/v7/{name}.json").read_text()) for name in names}
    result = {
        "status": "PASS_PHASE0_CURRENT_UPSTREAM_CAPABILITIES",
        "environments": {
            "federated": str(runtime / "envs/federated-v7"),
            "coreml_xgb": str(runtime / "envs/coreml-xgb-v7"),
            "external": str(runtime / "envs/external-v7"),
        },
        "results": results,
        "sources": {
            "flower_dp": "https://flower.ai/docs/framework/1.35/en/ref-api/flwr.serverapp.strategy.DifferentialPrivacyClientSideFixedClipping.html",
            "flower_accountant": "https://flower.ai/docs/framework/ref-api/flwr.serverapp.RdpAccountant.html",
            "flower_secagg": "https://flower.ai/docs/examples/flower-secure-aggregation.html",
            "coreml_xgboost": "https://apple.github.io/coremltools/docs-guides/source/xgboost-conversion.html",
            "openml": "https://docs.openml.org/",
        },
    }
    write(repo / "evidence/v7/PHASE0_QUALIFICATION.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("flower", "coreml", "openml", "aggregate"))
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    runtime = Path(os.environ["DEVICEGUARD_RUNTIME_ROOT"])
    result = {
        "flower": flower,
        "coreml": coreml,
        "openml": openml_mode,
        "aggregate": lambda root: aggregate(repo, root),
    }[args.mode](runtime)
    print(json.dumps({"mode": args.mode, "status": result["status"]}))


if __name__ == "__main__":
    main()
