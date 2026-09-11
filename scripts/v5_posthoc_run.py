"""Run and verify the complete V5 post-hoc operational diagnostics program."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from deviceguard.v5_posthoc.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Run canonical verifier before and after diagnostics",
    )
    args = parser.parse_args()
    repo = Path(os.environ.get("DEVICEGUARD_REPO", Path.cwd())).resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    ).resolve()
    verifier = [sys.executable, str(repo / "scripts/v5_verify.py"), "--verify"]
    if args.verify_existing:
        subprocess.run(verifier, cwd=repo, check=True)
    result = run(repo, runtime)
    if args.verify_existing:
        subprocess.run(verifier, cwd=repo, check=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
