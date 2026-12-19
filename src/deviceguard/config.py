"""Paths and fixed resource policy."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    """Resolved repository and runtime paths."""

    repo: Path
    runtime: Path
    data: Path
    models: Path
    runs: Path
    raw_evidence: Path
    canonical_evidence: Path

    @classmethod
    def from_environment(cls) -> Paths:
        repo = Path(os.environ.get("DEVICEGUARD_REPO", Path.cwd())).resolve()
        configured_root = os.environ.get("DEVICEGUARD_RUNTIME_ROOT")
        runtime = (
            Path(configured_root)
            if configured_root
            else Path.home() / ".local/share/deviceguard-ml-runtime"
        ).resolve()
        data = Path(os.environ.get("DEVICEGUARD_DATA_ROOT", runtime / "data")).resolve()
        models = Path(os.environ.get("DEVICEGUARD_MODEL_CACHE", runtime / "models")).resolve()
        return cls(
            repo=repo,
            runtime=runtime,
            data=data,
            models=models,
            runs=runtime / "runs",
            raw_evidence=runtime / "evidence" / "raw",
            canonical_evidence=runtime / "evidence" / "canonical",
        )

    def ensure(self) -> None:
        for path in (
            self.data / "raw",
            self.data / "staged",
            self.data / "curated",
            self.models,
            self.runs,
            self.raw_evidence,
            self.canonical_evidence,
        ):
            path.mkdir(parents=True, exist_ok=True)


MAX_HEAVY_GPU_JOBS = 1
MEMORY_HEAVY_CPU_WORKERS = 4
