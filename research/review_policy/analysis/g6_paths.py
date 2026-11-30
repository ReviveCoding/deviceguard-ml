"""Use the frozen package on WSL's native filesystem for all Linux workers."""
import hashlib
import os
from pathlib import Path
import tempfile
import zipfile


PACKAGE_NAME = "G6_DeviceGuard_Reproduction_EN"
ARCHIVE_SHA256 = "4c1377dea57c9dd6d56734a2bcff3a27304f85953ec9b9bb4206c5bd65ca98ba"


def locations():
    run = Path(os.environ.get("G6_RUN_ROOT", Path.home() / "g6/runs/baseline"))
    cache = Path.home() / "g6/reference"
    release = cache / PACKAGE_NAME
    return release, run / "data"


def prepare_cache():
    """Explicitly install the verified execution copy; locations() is read-only."""
    release, data = locations()
    root = Path(os.environ.get("G6_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
    cache = release.parent
    if not release.exists():
        cache.mkdir(parents=True, exist_ok=True)
        raw = root / "baseline" / (PACKAGE_NAME + ".zip")
        with raw.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA256:
                raise ValueError("Frozen release ZIP digest mismatch")
        # Populate privately. A concurrent launcher can publish the same complete release.
        with tempfile.TemporaryDirectory(dir=cache) as temp, zipfile.ZipFile(raw) as z:
            z.extractall(temp)
            try:
                (Path(temp) / PACKAGE_NAME).rename(release)
            except OSError:
                if not release.is_dir():
                    raise
    return release, data
