"""Verify every V6 Core ML artifact by hash and Linux static spec inspection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import coremltools as ct


def digest(path: Path) -> str:
    value = hashlib.sha256()
    paths = (
        [path] if path.is_file() else sorted(entry for entry in path.rglob("*") if entry.is_file())
    )
    for item in paths:
        value.update(item.relative_to(path.parent).as_posix().encode())
        value.update(item.read_bytes())
    return value.hexdigest()


def main() -> None:
    repo = Path.cwd().resolve()
    manifest = json.loads((repo / "artifacts/v6/COREML_ARTIFACT_MANIFEST.json").read_text())
    if manifest["COREML_RUNTIME_EXECUTION"] != "BLOCKED_EXTERNAL_MACOS_REQUIRED":
        raise RuntimeError("invalid Core ML runtime boundary")
    rows = []
    for name, record in manifest["artifacts"].items():
        path = Path(record["path"])
        if digest(path) != record["sha256"]:
            raise RuntimeError(f"Core ML hash mismatch: {name}")
        model = ct.models.MLModel(str(path), skip_model_load=True)
        spec = model.get_spec()
        if spec.WhichOneof("Type") != record["model_type"]:
            raise RuntimeError(f"Core ML type mismatch: {name}")
        if spec.specificationVersion != record["specification_version"]:
            raise RuntimeError(f"Core ML specification mismatch: {name}")
        rows.append(name)
    print(
        json.dumps(
            {
                "status": "PASS_STATIC_ONLY",
                "artifacts": rows,
                "runtime": "BLOCKED_EXTERNAL_MACOS_REQUIRED",
            }
        )
    )


if __name__ == "__main__":
    main()
