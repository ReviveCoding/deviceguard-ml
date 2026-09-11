from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from deviceguard.v6_posthoc.core import ANALYSIS_CLASSES, support_classification


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_posthoc_freeze_and_canonical_binding() -> None:
    repo = Path(__file__).parents[1]
    freeze = json.loads((repo / "configs/v6_posthoc/POSTHOC_DIAGNOSTICS_FREEZE.json").read_text())
    assert freeze["protocol_sha256"] == digest(
        repo / "configs/v6_posthoc/POSTHOC_DIAGNOSTICS_PROTOCOL.json"
    )
    assert freeze["canonical_v6_modification"] is False
    assert freeze["retraining"] is False


def test_support_rules() -> None:
    assert support_classification(1000, 30, 970) == "PRIMARY_REPORTABLE_SLICE"
    assert support_classification(500, 15, 485) == "EXPLORATORY_LOW_SUPPORT"
    assert support_classification(499, 14, 485) == "SUPPRESS"


def test_posthoc_tables_are_labeled_and_suppressed() -> None:
    repo = Path(__file__).parents[1]
    for path in (repo / "artifacts/v6_posthoc").glob("*.parquet"):
        table = pd.read_parquet(path)
        assert not table.empty
        assert set(table["analysis_class"].dropna()).issubset(ANALYSIS_CLASSES)
        if "support_classification" in table:
            suppressed = table["support_classification"] == "SUPPRESS"
            assert table.loc[suppressed, "average_precision"].isna().all()


def test_unavailable_diagnostics_fail_closed() -> None:
    repo = Path(__file__).parents[1]
    values = json.loads((repo / "artifacts/v6_posthoc/UNAVAILABLE_DIAGNOSTICS.json").read_text())
    assert "NOT_RUN" in values["compressed_row_level_slice_flips"]
    assert "NO_FORMAL_ACCOUNTANT" in values["dp_epsilon_utility_frontier"]
