"""Verify the exact six-entry V6 bytecode-cache repair overlay."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

CANONICAL_SCOPE = "canonical_manifest"
POSTHOC_SCOPE = "posthoc_manifest"
CANONICAL_TAG = "v6-wallet-edge-private-validated"
CANONICAL_COMMIT = "12a04143406f1bdfd6baa98882b9c6ef77c08d4d"
DIAGNOSTICS_TAG = "v6-wallet-edge-private-diagnostics-validated"
DIAGNOSTICS_COMMIT = "0018ad2d329c9cb2d59b505af8128d5efda4834d"
ORIGINAL_MANIFEST_SHA256 = "1dd7f0df608dd0052e1066f4782b3e61eeda9d465de8333b362fa16e23a94b9e"
ORIGINAL_POSTHOC_MANIFEST_SHA256 = (
    "534359650f09d6fae8eaef01c9ca1d1596c4d6174063249af81dd6b748007bb4"
)
CANONICAL_EXCLUSIONS = frozenset(
    {
        "src/deviceguard/v6/__pycache__/__init__.cpython-310.pyc",
        "src/deviceguard/v6/__pycache__/__init__.cpython-311.pyc",
        "src/deviceguard/v6/__pycache__/core.cpython-310.pyc",
        "src/deviceguard/v6/__pycache__/core.cpython-311.pyc",
    }
)
POSTHOC_EXCLUSIONS = frozenset(
    {
        "src/deviceguard/v6_posthoc/__pycache__/__init__.cpython-310.pyc",
        "src/deviceguard/v6_posthoc/__pycache__/core.cpython-310.pyc",
    }
)
SCOPE_CONTRACT = {
    CANONICAL_SCOPE: {
        "count": 4,
        "exclusions": CANONICAL_EXCLUSIONS,
        "manifest": "evidence/v6/V6_EVIDENCE_MANIFEST.json",
        "sha256": ORIGINAL_MANIFEST_SHA256,
        "tag": CANONICAL_TAG,
    },
    POSTHOC_SCOPE: {
        "count": 2,
        "exclusions": POSTHOC_EXCLUSIONS,
        "manifest": "evidence/v6_posthoc/POSTHOC_EVIDENCE_MANIFEST.json",
        "sha256": ORIGINAL_POSTHOC_MANIFEST_SHA256,
        "tag": DIAGNOSTICS_TAG,
    },
}


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def tag_commit(repo: Path, tag: str) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", f"{tag}^{{commit}}"], cwd=repo, text=True
    ).strip()


def tag_blob(repo: Path, tag: str, relative: str) -> bytes | None:
    result = subprocess.run(
        ["git", "show", f"{tag}:{relative}"],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout if result.returncode == 0 else None


def is_transient_python_cache(path: Path) -> bool:
    return "__pycache__" in path.parts or path.suffix.lower() in {".pyc", ".pyo"}


def _load_and_validate_overlay(repo: Path, exclusion_path: Path | None = None) -> dict[str, Any]:
    path = exclusion_path or repo / "evidence/v6_repair/TRANSIENT_MANIFEST_EXCLUSIONS.json"
    overlay = json.loads(path.read_text())
    all_names: list[str] = []
    for scope, contract in SCOPE_CONTRACT.items():
        section = overlay.get(scope)
        require(isinstance(section, dict), f"missing repair scope: {scope}")
        rows = section.get("exclusions")
        require(isinstance(rows, list), f"repair exclusions must be a list: {scope}")
        names = [row.get("path") for row in rows]
        expected = contract["exclusions"]
        count = contract["count"]
        require(
            len(names) == count and frozenset(names) == expected,
            f"repair exclusion set is not exact: {scope}",
        )
        require(len(names) == len(set(names)), f"duplicate repair exclusion: {scope}")
        require(section.get("frozen_exclusion_count") == count, f"invalid count: {scope}")
        require(section.get("path") == contract["manifest"], f"invalid manifest path: {scope}")
        require(section.get("sha256") == contract["sha256"], f"invalid manifest hash: {scope}")
        require(
            digest(repo / section["path"]) == contract["sha256"],
            f"historical manifest changed: {scope}",
        )
        all_names.extend(names)
    require(CANONICAL_EXCLUSIONS.isdisjoint(POSTHOC_EXCLUSIONS), "scope overlap")
    require(len(all_names) == 6 and len(set(all_names)) == 6, "total exclusion set is not six")
    require(overlay.get("total_frozen_exclusion_count") == 6, "invalid total exclusion count")
    return overlay


def validated_repair_exclusions(
    repo: Path,
    manifest: dict[str, Any],
    scope: str,
    exclusion_path: Path | None = None,
) -> frozenset[str]:
    require(scope in SCOPE_CONTRACT, f"unknown repair scope: {scope}")
    overlay = _load_and_validate_overlay(repo, exclusion_path)
    contract = SCOPE_CONTRACT[scope]
    rows = overlay[scope]["exclusions"]
    for row in rows:
        name = row["path"]
        record = manifest["files"].get(name)
        require(record is not None, f"excluded path absent from historical manifest: {name}")
        require(
            record
            == {
                "sha256": row.get("original_manifest_sha256"),
                "size_bytes": row.get("original_manifest_size_bytes"),
            },
            f"excluded record differs from historical manifest: {name}",
        )
        relative = Path(name)
        require(
            "__pycache__" in relative.parts and relative.suffix == ".pyc",
            f"excluded path is not bytecode cache: {name}",
        )
        require(
            row.get("reason") == "GENERATED_PYTHON_BYTECODE_CACHE_NOT_TAG_BACKED",
            f"invalid exclusion reason: {name}",
        )
        require(
            row.get("exclusion_scope") == "REPRODUCIBILITY_VERIFICATION_ONLY",
            f"invalid exclusion scope: {name}",
        )
        require(row.get("scientific_evidence") is False, f"scientific exclusion: {name}")
        require(
            row.get("model_or_prediction_artifact") is False, f"model/prediction exclusion: {name}"
        )
        require(row.get("tracked_in_relevant_historical_tag") is False, f"tracking claim: {name}")
        require(
            row.get("python_tag") in {"cpython-310", "cpython-311"}, f"invalid Python tag: {name}"
        )
        require((repo / row["source_py_path"]).is_file(), f"missing source: {name}")
        require(
            tag_blob(repo, str(contract["tag"]), name) is None,
            f"excluded path is tracked in relevant tag: {name}",
        )
    return frozenset(contract["exclusions"])


def verify_record(path: Path, item: dict[str, Any], label: str) -> None:
    require(path.is_file() and path.stat().st_size == item["size_bytes"], f"size: {label}")
    require(digest(path) == item["sha256"], f"hash: {label}")


def verify_tagged_manifest(
    repo: Path,
    manifest: dict[str, Any],
    tag: str,
    exclusions: frozenset[str],
) -> tuple[int, int]:
    tagged = 0
    runtime = 0
    for name, item in manifest["files"].items():
        if name in exclusions:
            continue
        if name.startswith("/"):
            verify_record(Path(name), item, name)
            runtime += 1
            continue
        blob = tag_blob(repo, tag, name)
        require(blob is not None, f"normal manifest path absent from tag: {name}")
        require(len(blob) == item["size_bytes"], f"tagged size: {name}")
        require(digest_bytes(blob) == item["sha256"], f"tagged hash: {name}")
        tagged += 1
    return tagged, runtime


def _git_diff_clean(repo: Path, tag: str, paths: tuple[str, ...], label: str) -> None:
    result = subprocess.run(["git", "diff", "--quiet", tag, "--", *paths], cwd=repo, check=False)
    require(result.returncode == 0, f"historical scientific content changed: {label}")


def verify_repair(repo: Path, runtime: Path) -> dict[str, Any]:
    require(tag_commit(repo, CANONICAL_TAG) == CANONICAL_COMMIT, "canonical V6 tag moved")
    require(tag_commit(repo, DIAGNOSTICS_TAG) == DIAGNOSTICS_COMMIT, "diagnostics V6 tag moved")
    canonical_path = repo / "evidence/v6/V6_EVIDENCE_MANIFEST.json"
    posthoc_path = repo / "evidence/v6_posthoc/POSTHOC_EVIDENCE_MANIFEST.json"
    require(digest(canonical_path) == ORIGINAL_MANIFEST_SHA256, "canonical manifest changed")
    require(digest(posthoc_path) == ORIGINAL_POSTHOC_MANIFEST_SHA256, "post-hoc manifest changed")
    canonical = json.loads(canonical_path.read_text())
    posthoc = json.loads(posthoc_path.read_text())
    canonical_exclusions = validated_repair_exclusions(repo, canonical, CANONICAL_SCOPE)
    posthoc_exclusions = validated_repair_exclusions(repo, posthoc, POSTHOC_SCOPE)

    repair_manifest = json.loads(
        (repo / "evidence/v6_repair/REPRODUCIBILITY_REPAIR_MANIFEST.json").read_text()
    )
    require(repair_manifest.get("scientific_change") is False, "invalid repair claim")
    require(
        repair_manifest.get("original_v6_manifest_sha256") == ORIGINAL_MANIFEST_SHA256,
        "repair canonical binding",
    )
    require(
        repair_manifest.get("original_v6_posthoc_manifest_sha256")
        == ORIGINAL_POSTHOC_MANIFEST_SHA256,
        "repair post-hoc binding",
    )
    for name, item in repair_manifest.get("files", {}).items():
        verify_record(repo / name, item, f"repair overlay: {name}")
    boundary = json.loads((repo / "evidence/v6_repair/CLAIM_BOUNDARY.json").read_text())
    require(
        boundary.get("repair_effect") == "REPRODUCIBILITY_METADATA_AND_VERIFIER_SEMANTICS_ONLY",
        "invalid repair effect",
    )
    require(
        all(value is False for key, value in boundary.items() if key.endswith("_change")),
        "scientific change claimed by repair boundary",
    )

    canonical_tagged, external_matches = verify_tagged_manifest(
        repo, canonical, CANONICAL_TAG, canonical_exclusions
    )
    posthoc_tagged, posthoc_runtime = verify_tagged_manifest(
        repo, posthoc, DIAGNOSTICS_TAG, posthoc_exclusions
    )
    require(len(canonical["files"]) == 136, "canonical manifest total")
    require(
        sum(not name.startswith("/") for name in canonical["files"]) == 89,
        "canonical repository total",
    )
    require(len(posthoc["files"]) == 44, "post-hoc manifest total")
    require(canonical_tagged == 85, "canonical tag-backed count")
    require(posthoc_tagged == 42, "post-hoc tag-backed count")
    require(external_matches == 47 and posthoc_runtime == 0, "external runtime count")

    _git_diff_clean(
        repo,
        CANONICAL_TAG,
        (
            "configs/v6",
            "artifacts/v6",
            "reports/v6",
            "evidence/v6",
            "apple_handoff/v6",
            "RUN_STATE_V6.json",
            "EXPERIMENT_LEDGER_V6.jsonl",
            "FINAL_STATUS_V6.md",
        ),
        "canonical V6",
    )
    _git_diff_clean(
        repo,
        DIAGNOSTICS_TAG,
        (
            "configs/v6_posthoc",
            "artifacts/v6_posthoc",
            "reports/v6_posthoc",
            "evidence/v6_posthoc",
            "dashboard/v6_posthoc",
            "src/deviceguard/v6_posthoc",
        ),
        "post-hoc V6",
    )
    require(
        runtime == Path(os.environ.get("DEVICEGUARD_RUNTIME_ROOT", str(runtime))),
        "runtime argument/environment mismatch",
    )
    return {
        "status": "PASS_REPRODUCIBILITY_REPAIR_NO_SCIENTIFIC_CHANGE",
        "canonical_tag_commit": CANONICAL_COMMIT,
        "diagnostics_tag_commit": DIAGNOSTICS_COMMIT,
        "canonical_manifest_sha256": ORIGINAL_MANIFEST_SHA256,
        "posthoc_manifest_sha256": ORIGINAL_POSTHOC_MANIFEST_SHA256,
        "canonical_transient_exclusions": 4,
        "posthoc_transient_exclusions": 2,
        "total_transient_exclusions": 6,
        "canonical_tag_backed_records": canonical_tagged,
        "posthoc_tag_backed_records": posthoc_tagged,
        "external_runtime_entries_verified": external_matches,
        "scientific_change": False,
    }


def main() -> None:
    repo = Path.cwd().resolve()
    runtime = Path(
        os.environ.get(
            "DEVICEGUARD_RUNTIME_ROOT", "/home/bjw-0/.local/share/deviceguard-ml-runtime"
        )
    )
    print(json.dumps(verify_repair(repo, runtime), sort_keys=True))


if __name__ == "__main__":
    main()
