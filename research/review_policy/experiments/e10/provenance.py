"""Verify the pre-E10 evidence before replay, and bind the local execution."""
import hashlib
from importlib.metadata import version
import os
import platform
import subprocess
import sys
from pathlib import Path

from e8.config import KO, PARENTS
from e8.runner import read, sha
from .config import E9, PROTOCOL_FILE, HISTORY, LEDGER_SHA, OUT, PROTOCOL, RECEIPT_SHA, ROOT


def environment():
    return dict(python=sys.version, executable=sys.executable, interpreter_sha256=sha(Path(sys.executable).resolve()),
                platform=platform.platform(), distribution=Path("/etc/os-release").read_text(),
                cpu=next(s.partition(":")[2].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                         if s.startswith("model name")), ram=Path("/proc/meminfo").read_text().splitlines()[0],
                affinity=sorted(os.sched_getaffinity(0)), gpu_used=False,
                packages={k:version(k) for k in ("numpy","scipy","pandas","scikit-learn","joblib","threadpoolctl")},
                threads={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
                                                          "POLARS_MAX_THREADS","PYTHONHASHSEED")})


def verify_inputs():
    def check(path, expected):
        actual = sha(path)
        if actual != expected:
            raise ValueError("input digest mismatch " + str(path))
        return actual
    pins = {"e9_index": check(E9/"RECEIPT.json", RECEIPT_SHA), "e9_attempts": {}}
    index = read(E9/"RECEIPT.json")
    for name, entry in index["attempts"].items():
        p = E9/name
        digest = check(p/"terminal.json", entry["terminal_sha256"])
        terminal = read(p/"terminal.json")
        if terminal["status"] != "complete" or terminal["outputs"] != entry["outputs"]:
            raise ValueError("E9 terminal payload " + name)
        for f, expected in terminal["outputs"].items():
            check(p/f, expected)
        pins["e9_attempts"][name] = dict(path=str(p),terminal_sha256=digest,outputs=terminal["outputs"])
    if len(pins["e9_attempts"]) != 11 or index["historical_runs"] != 1:
        raise ValueError("E9 attempt denominator")
    pins["e9_ledger"] = check(HISTORY/"ledger.npz",LEDGER_SHA)
    # The E7 receipt identities, including the KO terminal used here, were
    # authenticated by the pinned E9 freeze above.
    old_freeze = next(E9/k for k in index["attempts"] if k.startswith("freeze-"))
    pin = read(old_freeze/"result.json")
    upstream = pin["e7"]["research-ko"]
    check(KO/"terminal.json", upstream["terminal_sha256"])
    if read(KO/"terminal.json")["outputs"]["result.json"] != PARENTS["research-ko"][1]:
        raise ValueError("E7 research KO receipt")
    pins["e7"] = {str(KO/k):check(KO/k,upstream["outputs"][k]) for k in ("ledger_7.npz","frozen_7.joblib","result.json")}
    from e7.data import binding, manifest_from
    raw = binding(manifest_from(ROOT/"docs/E7_INPUTS.json"), "ieee")
    pins["raw_ieee"] = dict(path=str(raw),sha256=check(raw,pin["raw"]["sha256"]))
    pins["report"] = index["report"]
    pins["e9_history"] = dict(complete_days=13,old_targets=index["decision"]["old_targets"])
    if pins["e9_history"]["old_targets"] != 0:
        raise ValueError("old p_C targets")
    return pins


def freeze(path):
    before = OUT/"checkout-before.json"
    current = lambda *args:subprocess.check_output(["git",*args],cwd=ROOT)
    head = current("rev-parse","HEAD").decode().strip()
    branch = current("branch","--show-current").decode().strip()
    if not branch:
        raise ValueError("named branch required")
    # A fresh checkout can run the same command without a previous campaign's
    # pre-edit record. Always capture the exact worktree at freeze as well.
    files = (ROOT/p for p in current("ls-files","--modified","--others","--exclude-standard","-z").decode().split("\0") if p)
    return dict(protocol=PROTOCOL, protocol_sha256=sha(PROTOCOL_FILE), initial_checkout=read(before) if before.exists() else None,
                initial_checkout_sha256=sha(before) if before.exists() else None,
                head=head, branch=branch, git_status=current("status","--short","--branch").decode(),
                git_diff_sha256=hashlib.sha256(current("diff","--binary","HEAD")).hexdigest(),
                dirty_files={str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()},
                environment=environment(), inputs=verify_inputs(), output_root=str(OUT), attempt_path=str(path),
                seeds=dict(E9_fit=307,calibration=731,utility=731))
