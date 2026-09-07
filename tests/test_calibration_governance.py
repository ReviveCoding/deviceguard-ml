from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deviceguard.calibration import Calibrator, fit_calibrators
from deviceguard.config import Paths
from deviceguard.governance import append_jsonl, sha256_file, sha256_json, write_json
from deviceguard.metrics import classification_metrics, time_block_bootstrap_difference


def test_all_calibrators_produce_probabilities() -> None:
    scores = np.array([0.01, 0.05, 0.10, 0.30, 0.60, 0.90] * 8)
    labels = np.array([0, 0, 0, 0, 1, 1] * 8)
    candidates = fit_calibrators(scores, labels)
    assert [item.method for item in candidates] == ["none", "platt", "isotonic", "beta"]
    for candidate in candidates:
        transformed = candidate.transform(scores)
        assert transformed.shape == scores.shape
        assert np.all((transformed >= 0) & (transformed <= 1))
    with np.testing.assert_raises(ValueError):
        Calibrator("unknown").transform(scores)


def test_atomic_json_hash_and_jsonl(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "value.json"
    value = {"b": 2, "a": [1, 3]}
    write_json(target, value)
    assert json.loads(target.read_text()) == value
    assert len(sha256_file(target)) == 64
    assert sha256_json(value) == sha256_json({"a": [1, 3], "b": 2})
    ledger = tmp_path / "ledger.jsonl"
    append_jsonl(ledger, value)
    append_jsonl(ledger, {"status": "PASS"})
    assert len(ledger.read_text().splitlines()) == 2


def test_paths_resolve_and_create(monkeypatch, tmp_path: Path) -> None:
    repo, runtime = tmp_path / "repo", tmp_path / "runtime"
    repo.mkdir()
    monkeypatch.setenv("DEVICEGUARD_REPO", str(repo))
    monkeypatch.setenv("DEVICEGUARD_RUNTIME_ROOT", str(runtime))
    monkeypatch.delenv("DEVICEGUARD_DATA_ROOT", raising=False)
    monkeypatch.delenv("DEVICEGUARD_MODEL_CACHE", raising=False)
    paths = Paths.from_environment()
    paths.ensure()
    assert paths.canonical_evidence.is_dir()
    assert (runtime / "data" / "curated").is_dir()


def test_time_block_bootstrap_is_paired_and_finite() -> None:
    days = np.repeat(np.array(["d1", "d2", "d3", "d4"]), 10)
    y = np.tile(np.array([0] * 8 + [1] * 2), 4)
    baseline = np.tile(np.linspace(0.05, 0.9, 10), 4)
    candidate = np.clip(baseline + np.tile(np.linspace(-0.01, 0.02, 10), 4), 0, 1)
    result = time_block_bootstrap_difference(days, y, candidate, baseline, replicates=40, seed=4)
    assert result["bootstrap_replicates"] == 40
    assert result["ci_low"] <= result["estimate"] <= result["ci_high"]
    assert classification_metrics(y, candidate).rows == 40
