"""Fail-closed V7 parent and environment preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPAIR_COMMIT = "89af8e90a8affcee0dcac5922b775e29f28060aa"
SCIENTIFIC_COMMIT = "0018ad2d329c9cb2d59b505af8128d5efda4834d"
CANONICAL_COMMIT = "12a04143406f1bdfd6baa98882b9c6ef77c08d4d"
MANIFESTS = {
    "v5_canonical": "artifacts/v5/FINAL_EVIDENCE_MANIFEST.json",
    "v5_posthoc": "artifacts/v5_posthoc/POSTHOC_EVIDENCE_MANIFEST.json",
    "v6_v5_baseline": "evidence/v6/BASELINE_V5_V5_POSTHOC_HASH_MANIFEST.json",
    "v6_canonical": "evidence/v6/V6_EVIDENCE_MANIFEST.json",
    "v6_posthoc": "evidence/v6_posthoc/POSTHOC_EVIDENCE_MANIFEST.json",
    "v6_repair": "evidence/v6_repair/REPRODUCIBILITY_REPAIR_MANIFEST.json",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def git(repo: Path, *args: str) -> str:
    dot_git = repo / ".git"
    command = ["git"]
    if dot_git.is_file():
        raw = dot_git.read_text().strip().removeprefix("gitdir: ")
        if len(raw) > 2 and raw[1:3] == ":/":
            raw = f"/mnt/{raw[0].lower()}/{raw[3:]}"
        command.extend([f"--git-dir={raw}", f"--work-tree={repo}"])
    return subprocess.check_output([*command, *args], cwd=repo, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    require(git(repo, "rev-parse", "HEAD") == REPAIR_COMMIT, "unexpected V7 starting HEAD")
    require(git(repo, "branch", "--show-current") == "v7-wallet-privacy-deployment", "branch")
    tags = {
        "v6-wallet-edge-private-validated": CANONICAL_COMMIT,
        "v6-wallet-edge-private-diagnostics-validated": SCIENTIFIC_COMMIT,
        "v6-wallet-edge-private-diagnostics-reproducibility-repaired": REPAIR_COMMIT,
    }
    for tag, expected in tags.items():
        require(git(repo, "rev-list", "-n", "1", tag) == expected, f"tag moved: {tag}")
    require(not git(repo, "diff", "--name-only"), "tracked worktree changes before V7")
    require(not git(repo, "diff", "--cached", "--name-only"), "staged changes before V7")
    processes = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    active = [
        line.strip()
        for line in processes.splitlines()
        if ("scripts/v5_" in line or "scripts/v6_" in line) and "v7_preflight.py" not in line
    ]
    require(not active, f"historical job active: {active}")

    scripts = [
        [sys.executable, "scripts/v5_verify.py", "--verify"],
        [sys.executable, "scripts/v5_posthoc_verify.py"],
        [sys.executable, "scripts/v6_verify.py", "--verify"],
        [sys.executable, "scripts/v6_posthoc_verify.py", "--verify"],
        [sys.executable, "scripts/v6_coreml_verify.py"],
        [sys.executable, "scripts/v6_reproducibility_repair_verify.py"],
    ]
    verifier_results: list[dict[str, Any]] = []
    for command in scripts:
        result = subprocess.run(command, cwd=repo, text=True, capture_output=True, check=False)
        require(result.returncode == 0, f"parent verifier failed: {command}: {result.stderr}")
        verifier_results.append({"command": command[1:], "status": "PASS", "stdout": result.stdout})

    v6_manifest = json.loads((repo / MANIFESTS["v6_canonical"]).read_text())
    external = {name: item for name, item in v6_manifest["files"].items() if name.startswith("/")}
    require(len(external) == 47, "unexpected V6 external evidence count")
    for name, item in external.items():
        path = Path(name)
        require(path.is_file(), f"missing external evidence: {name}")
        require(
            path.stat().st_size == item["size_bytes"] and digest(path) == item["sha256"],
            f"external evidence mismatch: {name}",
        )

    gpu_text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    import torch

    require(torch.cuda.is_available(), "PyTorch CUDA unavailable")
    baseline = {
        "status": "PASS_V7_BASELINE_PARENT_IMMUTABLE",
        "scientific_parent": {
            "tag": "v6-wallet-edge-private-diagnostics-validated",
            "commit": SCIENTIFIC_COMMIT,
        },
        "reproducibility_parent": {
            "tag": "v6-wallet-edge-private-diagnostics-reproducibility-repaired",
            "commit": REPAIR_COMMIT,
        },
        "v6_canonical": {"tag": "v6-wallet-edge-private-validated", "commit": CANONICAL_COMMIT},
        "manifest_bindings": {
            key: {"path": value, "sha256": digest(repo / value)} for key, value in MANIFESTS.items()
        },
        "external_runtime_artifacts": external,
        "external_runtime_artifact_count": len(external),
        "historical_jobs": active,
        "verifiers": verifier_results,
        "cuda": {
            "nvidia_smi": gpu_text,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "device_count": torch.cuda.device_count(),
        },
        "upstream_primary_sources": [
            "https://flower.ai/docs/framework/1.35/en/ref-api/flwr.serverapp.strategy.DifferentialPrivacyClientSideFixedClipping.html",
            "https://flower.ai/docs/framework/ref-api/flwr.serverapp.RdpAccountant.html",
            "https://flower.ai/docs/examples/flower-secure-aggregation.html",
            "https://apple.github.io/coremltools/docs-guides/source/xgboost-conversion.html",
        ],
    }
    destination = repo / "evidence/v7/V7_BASELINE_MANIFEST.json"
    if args.write_baseline:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": baseline["status"], "external": len(external), "gpu": gpu_text}))


if __name__ == "__main__":
    main()
