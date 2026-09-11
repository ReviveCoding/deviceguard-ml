from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
WF = ROOT / ".github/workflows"


def workflows():
    return list(WF.glob("*.yml"))


def load(path: Path):
    data = yaml.safe_load(path.read_text())
    if True in data and "on" not in data:
        data["on"] = data.pop(True)
    return data


def test_yaml_and_action_pins() -> None:
    for p in workflows():
        assert isinstance(load(p), dict)
        for ref in re.findall(r"^\s*-?\s*uses:\s*([^\s#]+)", p.read_text(), re.M):
            assert re.search(r"@[0-9a-f]{40}$", ref), (p, ref)


def test_permissions_and_manual_self_hosted() -> None:
    for p in workflows():
        data = load(p)
        assert data.get("permissions") == {"contents": "read"}
        text = p.read_text()
        if "self-hosted" in text:
            assert (
                set(data["on"]) == {"workflow_dispatch"}
                and "pull_request_target" not in text
                and "pull_request:" not in text
                and "push:" not in text
            )


def test_unique_required_check_names() -> None:
    names = []
    for p in workflows():
        names += [j.get("name") for j in load(p).get("jobs", {}).values()]
    required = {
        "DeviceGuard / Ubuntu Core",
        "DeviceGuard / Windows Portability",
        "DeviceGuard / macOS CoreML Runtime",
        "DeviceGuard / Full Evidence",
    }
    assert required <= set(names) and len(names) == len(set(names))


def test_manifest_classifies_every_test() -> None:
    m = json.loads((ROOT / "configs/ci/HOSTED_TEST_MANIFEST.json").read_text())
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_*.py")}
    assert actual == set(m["ubuntu"]) | set(m["windows"]) | set(m["excluded"])
