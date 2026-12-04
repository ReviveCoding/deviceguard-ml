"""Replay the frozen V5 audit using its recorded tag identities and the current worktree.

The two published tags were reauthored with unchanged trees. Validate both identities and
the shared tree before exposing the historical names to the frozen audit subprocesses.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# tag: (original commit, reauthored commit, common tree)
TAGS = {
    "v5-edge-controlled-external-validated": (
        "be7e28c1cf69058e4235e655ec1d74206e9401cb",
        "6032c0183cbd83cf5c421dcd46ed48a82aceb98d",
        "15a63cf25ab58fd8b7a989848abb30e90d1ff2f2",
    ),
    "v5-operational-diagnostics-validated": (
        "400d1c42371083880ec6c3ba7400cae2ac4130e4",
        "c2d853450fd6f316b23ec0cd616edfdcfa537444",
        "b1948cf7f6082cfce6e21dadbf75a095da403b3c",
    ),
}


def historical_environment(root, temporary, tags):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    for name, (original, reauthored, tree) in tags.items():
        ref = f"refs/tags/{name}"
        if git("rev-parse", ref + "^{commit}") not in (original, reauthored):
            raise ValueError(f"unexpected published tag commit: {name}")
        if git("rev-parse", ref + "^{tree}") != tree:
            raise ValueError(f"unexpected published tree: {name}")
        available = subprocess.run(
            ["git", "cat-file", "-e", original + "^{commit}"], cwd=root, capture_output=True
        )
        if available.returncode:
            git("fetch", "--no-tags", "--no-write-fetch-head", "origin", original)
        if git("rev-parse", original + "^{tree}") != tree:
            raise ValueError(f"unexpected original release tree: {name}")

    git("init", "--quiet", "--bare", str(temporary))
    objects = git("rev-parse", "--path-format=absolute", "--git-path", "objects")
    (temporary / "objects/info/alternates").write_text(objects + "\n", encoding="utf-8")
    env = dict(os.environ, GIT_DIR=str(temporary), GIT_WORK_TREE=str(root))
    subprocess.run(
        ["git", "update-ref", "HEAD", git("rev-parse", "HEAD")], env=env, cwd=root, check=True
    )
    subprocess.run(["git", "read-tree", "HEAD"], env=env, cwd=root, check=True)
    for name, (original, _, _) in tags.items():
        subprocess.run(
            ["git", "update-ref", f"refs/tags/{name}", original], env=env, cwd=root, check=True
        )
    return env


def main():
    with tempfile.TemporaryDirectory() as directory:
        env = historical_environment(ROOT, Path(directory), TAGS)
        for step in ("audit", "reports", "figures", "finalize"):
            script = ROOT / "scripts" / f"v5_posthoc_slicing_{step}.py"
            subprocess.run([sys.executable, str(script), "--verify"], env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
