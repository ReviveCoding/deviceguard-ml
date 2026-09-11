"""Persist a non-destructive current-environment qualification for V5 recovery."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

from deviceguard.config import Paths
from deviceguard.governance import sha256_file, utc_now, write_json


def _recovery_module(repo: Path) -> ModuleType:
    path = repo / "scripts/v5_recovery_audit.py"
    spec = importlib.util.spec_from_file_location("v5_recovery_audit", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load V5 recovery verifier")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def qualify(paths: Paths) -> dict[str, Any]:
    """Re-run validation-only checks without rewriting the recovery frontier."""
    module = _recovery_module(paths.repo)
    freeze_a_path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json"
    freeze_a = json.loads(freeze_a_path.read_text())
    development_path = paths.repo / "artifacts/v5/DEVELOPMENT_RESULTS.json"
    development = json.loads(development_path.read_text())
    immutable = module._immutable_history(paths)
    if immutable["git_index_lock_present"]:
        raise RuntimeError("git index lock present")
    data, roles = module._data(paths, freeze_a)
    models = module._load_and_check_models(paths, freeze_a, development, roles)
    gpu = module._gpu_qualification()
    tabpfn = module._tabpfn_live(paths, freeze_a)
    result: dict[str, Any] = {
        "audit": "DEVICEGUARD_V5_CURRENT_ENVIRONMENT_REQUALIFICATION",
        "qualified_at": utc_now(),
        "status": "PASS",
        "protocol_id": freeze_a["protocol_id"],
        "non_destructive": True,
        "retraining_performed": False,
        "immutable_history": immutable,
        "gpu_requalification": gpu,
        "tabpfn": tabpfn,
        "data": data,
        "models": models,
        "freeze_bindings": {
            "freeze_a_sha256": sha256_file(freeze_a_path),
            "distillation_teacher_sha256": sha256_file(
                paths.repo / "FREEZE_MANIFEST_V5_DISTILLATION_TEACHER.json"
            ),
            "recovery_audit_sha256": sha256_file(
                paths.repo / "artifacts/v5/POWER_LOSS_RECOVERY_AUDIT.json"
            ),
        },
        "active_competing_compute_processes": gpu["active_external_compute_processes_before_smoke"],
    }
    write_json(paths.repo / "artifacts/v5/ENVIRONMENT_REQUALIFICATION_616_92.json", result)
    return result


if __name__ == "__main__":
    outcome = qualify(Paths.from_environment())
    print(json.dumps({"status": outcome["status"], "protocol_id": outcome["protocol_id"]}))
