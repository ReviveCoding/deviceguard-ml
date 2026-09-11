from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).parents[1]
SCRIPTS = REPO / "scripts"
OVERLAY = REPO / "evidence/v6_repair/TRANSIENT_MANIFEST_EXCLUSIONS.json"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


repair = load_script("v6_reproducibility_repair_verify")
v6_verify = load_script("v6_verify")
v6_posthoc_verify = load_script("v6_posthoc_verify")


def historical_manifest(scope: str) -> dict[str, object]:
    path = repair.SCOPE_CONTRACT[scope]["manifest"]
    return json.loads((REPO / path).read_text())


def test_canonical_posthoc_and_total_sets_are_exact() -> None:
    canonical = repair.validated_repair_exclusions(
        REPO, historical_manifest(repair.CANONICAL_SCOPE), repair.CANONICAL_SCOPE
    )
    posthoc = repair.validated_repair_exclusions(
        REPO, historical_manifest(repair.POSTHOC_SCOPE), repair.POSTHOC_SCOPE
    )
    assert canonical == repair.CANONICAL_EXCLUSIONS
    assert posthoc == repair.POSTHOC_EXCLUSIONS
    assert len(canonical) == 4
    assert len(posthoc) == 2
    assert canonical.isdisjoint(posthoc)
    assert len(canonical | posthoc) == 6


def test_all_six_are_untracked_bytecode_with_tracked_sources() -> None:
    overlay = json.loads(OVERLAY.read_text())
    for scope, tag in (
        (repair.CANONICAL_SCOPE, repair.CANONICAL_TAG),
        (repair.POSTHOC_SCOPE, repair.DIAGNOSTICS_TAG),
    ):
        for row in overlay[scope]["exclusions"]:
            path = Path(row["path"])
            assert "__pycache__" in path.parts and path.suffix == ".pyc"
            assert (REPO / row["source_py_path"]).is_file()
            assert repair.tag_blob(REPO, tag, row["source_py_path"]) is not None
            assert repair.tag_blob(REPO, tag, row["path"]) is None
            assert row["scientific_evidence"] is False
            assert row["model_or_prediction_artifact"] is False


def test_both_historical_manifest_hashes_are_unchanged() -> None:
    assert repair.digest(REPO / "evidence/v6/V6_EVIDENCE_MANIFEST.json") == (
        repair.ORIGINAL_MANIFEST_SHA256
    )
    assert repair.digest(REPO / "evidence/v6_posthoc/POSTHOC_EVIDENCE_MANIFEST.json") == (
        repair.ORIGINAL_POSTHOC_MANIFEST_SHA256
    )


def invalid_overlay(tmp_path: Path, mutate: object) -> Path:
    overlay = json.loads(OVERLAY.read_text())
    mutate(overlay)
    path = tmp_path / "invalid-exclusions.json"
    path.write_text(json.dumps(overlay))
    return path


def test_artificial_fifth_canonical_exclusion_fails(tmp_path: Path) -> None:
    def mutate(overlay: dict[str, object]) -> None:
        section = overlay[repair.CANONICAL_SCOPE]
        fifth = dict(section["exclusions"][0])
        fifth["path"] = "src/deviceguard/v6/__pycache__/fifth.cpython-310.pyc"
        section["exclusions"].append(fifth)
        section["frozen_exclusion_count"] = 5

    path = invalid_overlay(tmp_path, mutate)
    with pytest.raises(RuntimeError, match="not exact: canonical_manifest"):
        repair.validated_repair_exclusions(
            REPO, historical_manifest(repair.CANONICAL_SCOPE), repair.CANONICAL_SCOPE, path
        )


def test_artificial_third_posthoc_exclusion_fails(tmp_path: Path) -> None:
    def mutate(overlay: dict[str, object]) -> None:
        section = overlay[repair.POSTHOC_SCOPE]
        third = dict(section["exclusions"][0])
        third["path"] = "src/deviceguard/v6_posthoc/__pycache__/third.cpython-310.pyc"
        section["exclusions"].append(third)
        section["frozen_exclusion_count"] = 3

    path = invalid_overlay(tmp_path, mutate)
    with pytest.raises(RuntimeError, match="not exact: posthoc_manifest"):
        repair.validated_repair_exclusions(
            REPO, historical_manifest(repair.POSTHOC_SCOPE), repair.POSTHOC_SCOPE, path
        )


def test_artificial_seventh_total_exclusion_fails(tmp_path: Path) -> None:
    def mutate(overlay: dict[str, object]) -> None:
        overlay["unexpected_scope"] = {
            "exclusions": [{"path": "src/deviceguard/v6/__pycache__/seventh.pyc"}]
        }
        overlay["total_frozen_exclusion_count"] = 7

    path = invalid_overlay(tmp_path, mutate)
    with pytest.raises(RuntimeError, match="total exclusion count"):
        repair.validated_repair_exclusions(
            REPO, historical_manifest(repair.CANONICAL_SCOPE), repair.CANONICAL_SCOPE, path
        )


def test_arbitrary_missing_result_record_fails_closed() -> None:
    manifest = {
        "files": {"artifacts/v6/missing-result.json": {"size_bytes": 10, "sha256": "0" * 64}}
    }
    with pytest.raises(RuntimeError, match="normal manifest path absent"):
        repair.verify_tagged_manifest(REPO, manifest, repair.CANONICAL_TAG, frozenset())


def test_future_manifest_enumerators_ignore_bytecode(tmp_path: Path) -> None:
    canonical = v6_verify.canonical_files(REPO, tmp_path)
    posthoc = v6_posthoc_verify.files(REPO)
    assert all(not repair.is_transient_python_cache(path) for path in canonical)
    assert all(not repair.is_transient_python_cache(path) for path in posthoc)
    assert repair.is_transient_python_cache(
        REPO / "src/deviceguard/v6/__pycache__/core.cpython-310.pyc"
    )


def test_scientific_tagged_blobs_remain_unchanged() -> None:
    canonical = historical_manifest(repair.CANONICAL_SCOPE)
    posthoc = historical_manifest(repair.POSTHOC_SCOPE)
    assert repair.verify_tagged_manifest(
        REPO, canonical, repair.CANONICAL_TAG, repair.CANONICAL_EXCLUSIONS
    ) == (85, 47)
    assert repair.verify_tagged_manifest(
        REPO, posthoc, repair.DIAGNOSTICS_TAG, repair.POSTHOC_EXCLUSIONS
    ) == (42, 0)


def test_external_runtime_mismatch_remains_hard_failure(tmp_path: Path) -> None:
    path = tmp_path / "runtime-model.bin"
    path.write_bytes(b"immutable")
    manifest = {"files": {str(path): {"size_bytes": 9, "sha256": "0" * 64}}}
    with pytest.raises(RuntimeError, match="hash"):
        repair.verify_tagged_manifest(REPO, manifest, repair.CANONICAL_TAG, frozenset())


def test_no_v6_scientific_or_posthoc_content_changed() -> None:
    comparisons = (
        (
            repair.CANONICAL_TAG,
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
        ),
        (
            repair.DIAGNOSTICS_TAG,
            (
                "configs/v6_posthoc",
                "artifacts/v6_posthoc",
                "reports/v6_posthoc",
                "evidence/v6_posthoc",
                "dashboard/v6_posthoc",
                "src/deviceguard/v6_posthoc",
            ),
        ),
    )
    for tag, paths in comparisons:
        result = subprocess.run(
            ["git", "diff", "--quiet", tag, "--", *paths], cwd=REPO, check=False
        )
        assert result.returncode == 0
