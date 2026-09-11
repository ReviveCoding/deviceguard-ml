from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_fixture_is_synthetic_and_hash_bound() -> None:
    b = json.loads((ROOT / "ci/coreml/MODEL_BINDING.json").read_text())
    i = json.loads((ROOT / b["synthetic_inputs"]["path"]).read_text())
    e = json.loads((ROOT / b["expected_source_outputs"]["path"]).read_text())
    assert (
        i["fixture_kind"] == e["fixture_kind"] == "CI_RUNTIME_PARITY_FIXTURE"
        and i["row_count"] == 32
    )
    assert sha(ROOT / b["synthetic_inputs"]["path"]) == b["synthetic_inputs"]["sha256"]
    assert (
        sha(ROOT / b["expected_source_outputs"]["path"]) == b["expected_source_outputs"]["sha256"]
    )
    assert sha(ROOT / b["tracked_coreml_model"]["path"]) == b["tracked_coreml_model"]["sha256"]
    text = (ROOT / "ci/coreml/synthetic_inputs.json").read_text().lower()
    assert (
        "transaction_id" not in text
        and "locked" not in text
        and all(r["fixture_id"].startswith("synthetic-") for r in i["rows"])
    )
    assert [r["fixture_id"] for r in i["rows"]] == [r["fixture_id"] for r in e["scores"]]
