import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deviceguard.config import Paths
from deviceguard.v2_external import IEEE_EDGE_FEATURES, assign_ieee_roles, prepare_external
from deviceguard.v2_tabpfn import main as tabpfn_main


def test_v1_immutable_artifacts_still_match_snapshot() -> None:
    root = Path(__file__).resolve().parents[1]
    snapshot = json.loads((root / "artifacts/v2/V1_IMMUTABILITY.json").read_text())
    assert snapshot["all_identical"]
    for item in snapshot["protected_files"]:
        digest = hashlib.sha256((root / item["path"]).read_bytes()).hexdigest()
        assert digest == item["v1_sha256"]


def test_v2_evidence_is_separate_from_v1() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "evidence/v2").is_dir()
    assert (root / "artifacts/v2").is_dir()
    assert (root / "reports/v2").is_dir()
    assert (root / "FREEZE_MANIFEST.json").is_file()


def test_ieee_roles_are_temporal_and_locked_last() -> None:
    times = np.array([50, 10, 20, 60, 30, 40, 70, 80, 90, 100])
    roles = assign_ieee_roles(times)
    order = np.argsort(times)
    rank = {
        name: index
        for index, name in enumerate(
            ["FIT", "VALIDATION", "CALIBRATION", "POLICY", "CANDIDATE_SELECTION", "LOCKED_FUTURE"]
        )
    }
    assert [rank[x] for x in roles[order]] == sorted(rank[x] for x in roles[order])
    assert roles[np.argmax(times)] == "LOCKED_FUTURE"


def test_ieee_anonymous_features_are_not_edge_claims() -> None:
    assert not any(feature.startswith(("V", "C", "D")) for feature in IEEE_EDGE_FEATURES)


def test_ieee_external_freezes_roles_before_label_readout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".kaggle").mkdir(parents=True)
    (home / ".kaggle/kaggle.json").write_text("{}")
    repo = tmp_path / "repo"
    runtime = tmp_path / "runtime"
    raw = runtime / "data/raw/ieee-cis"
    raw.mkdir(parents=True)
    pd.DataFrame(
        {
            "TransactionID": np.arange(20),
            "TransactionDT": np.arange(20) * 10,
            "isFraud": [0, 1] * 10,
            "TransactionAmt": np.linspace(1, 20, 20),
            "ProductCD": ["W"] * 20,
            "C1": np.arange(20),
            "V1": np.arange(20),
        }
    ).to_csv(raw / "train_transaction.csv", index=False)
    pd.DataFrame({"TransactionID": np.arange(20), "id_01": np.arange(20)}).to_csv(
        raw / "train_identity.csv", index=False
    )
    repo.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("DEVICEGUARD_REPO", str(repo))
    monkeypatch.setenv("DEVICEGUARD_RUNTIME_ROOT", str(runtime))
    monkeypatch.setenv("DEVICEGUARD_DATA_ROOT", str(runtime / "data"))
    paths = Paths.from_environment()
    with pytest.raises(RuntimeError, match="protocol frozen"):
        prepare_external(paths)
    freeze = json.loads((repo / "FREEZE_MANIFEST_V2_EXTERNAL.json").read_text())
    assert freeze["role_counts"]["LOCKED_FUTURE"] > 0
    assert "C1" in freeze["feature_contracts"]["IEEE_FULL"]
    assert "C1" not in freeze["feature_contracts"]["IEEE_EDGE"]


def test_tabpfn_preflight_never_bypasses_weight_acceptance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["v2_tabpfn", "--freeze-and-run"])
    with pytest.raises(RuntimeError, match="BLOCKED_USER_ACTION"):
        tabpfn_main()
