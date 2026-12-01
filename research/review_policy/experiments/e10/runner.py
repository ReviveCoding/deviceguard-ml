"""Hash-bound, append-only E10 stages and campaign receipt."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter, process_time
import zipfile

from e8.runner import read, sha, sources as upstream_sources
from .config import PROTOCOL_FILE, OUT, ROOT, STAGES, dry_run

DEPS = dict(freeze=(), **{"dry-run":("freeze",)}, synthetic=("dry-run",), equivalence=("synthetic",),
            historical=("equivalence",), verify=("historical",), cost=("historical","verify"),
            systems=("verify",), tests=("synthetic",), report=STAGES[:-1])
POLICY = ("calibration","models","policy","study","synthetic","provenance")
MODULES = dict(freeze=POLICY, synthetic=("synthetic",), equivalence=("study",), historical=("study",),
               verify=("audit","audit_tables"), cost=("cost",), systems=("systems",), report=("report",))


def write(path, payload):
    from e7.storage import serial
    content = json.dumps(payload,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2,default=serial)
    with path.open("x") as f:
        f.write(content+"\n")


def guarded_plan():
    """Check the actual plan body with Python's audit hook enabled."""
    armed = True
    def guard(event, args):
        if armed and (event == "open" or event.startswith(("socket.","subprocess.","os.system","os.spawn","os.exec","os.fork"))):
            raise RuntimeError("unexpected dry-run activity " + event)
    sys.addaudithook(guard)
    try:
        plan = dry_run()
    finally:
        armed = False
    return dict(plan, checked_with="file/process/network audit hook around plan")


def bindings(stage):
    files = [ROOT/"experiments/e10"/(k+".py") for k in ("runner","config",*MODULES.get(stage,()))]
    files += [PROTOCOL_FILE, ROOT/"scripts/start.sh"]
    if stage == "freeze":
        files += [ROOT/p for p in upstream_sources()]
        files += list((ROOT/"experiments/e9").glob("*.py"))
        files += [ROOT/"docs/SLOT_VALUE.md",ROOT/"tests/test_e10.py"]
    if stage == "tests":
        files += list((ROOT/"tests").glob("test_*.py"))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}


def run_tests(path):
    command = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
    log = path/"unittest.log"
    with log.open("xb") as f:
        proc = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    output = log.read_text()
    count = re.search(r"^Ran (\d+) tests? in ([0-9.]+)s$",output,re.M)
    if proc.returncode != 0 or not count or output.rstrip().splitlines()[-1] != "OK":
        raise ValueError("repository regression failure; see unittest.log")
    return dict(command=command, passed=int(count[1]), seconds=float(count[2]), failed=0, log_sha256=sha(log))


def dispatch(stage,path,deps):
    if stage == "freeze":
        from .provenance import freeze
        result = freeze(path)
        sources = bindings(stage)
        # Preserve the prospective checking and costing implementations as well.
        # A later technical recount gets its own stage fingerprint and receipt.
        for k in ("verify","cost","systems"):
            sources.update(bindings(k))
        with zipfile.ZipFile(path/"frozen-source.zip","x",zipfile.ZIP_DEFLATED) as z:
            for name in sources:
                z.write(ROOT/name,name)
        return dict(result,sources=sources)
    if stage == "dry-run":
        return guarded_plan()
    if stage == "synthetic":
        from .synthetic import exercise
        return exercise()
    if stage == "equivalence":
        from .study import equivalence
        return equivalence(path)
    if stage == "historical":
        from .study import historical_run
        return historical_run(path)
    if stage == "tests":
        return run_tests(path)
    from importlib import import_module
    mod = import_module("e10."+("audit" if stage=="verify" else stage))
    return mod.run(path, deps)


def completed(path, term):
    outputs = {f.name for f in path.iterdir() if f.is_file() and f.name != "terminal.json"}
    if (not {"registered.json","result.json"} <= outputs or outputs != set(term["outputs"])
            or any(sha(path/k) != v for k,v in term["outputs"].items())):
        raise ValueError("published files changed " + str(path))


def run(stage, resolved, refresh):
    if stage in resolved:
        return resolved[stage]
    deps = {k:run(k,resolved,refresh) for k in DEPS[stage]}
    pins = bindings(stage)
    evidence = dict(sources=pins, dependencies={k:dict(path=str(p), terminal_sha256=sha(p/"terminal.json")) for k,p in deps.items()})
    if stage == "freeze":
        from .provenance import environment
        evidence["environment"] = environment()
        evidence["head"] = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    fingerprint = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    prior = []
    recovery = None
    for old in sorted(OUT.glob(stage+"-*"), reverse=True):
        if not old.is_dir():
            continue
        term = read(old/"terminal.json") if (old/"terminal.json").exists() else dict(status="incomplete")
        reg = read(old/"registered.json") if (old/"registered.json").exists() else {}
        if term["status"] == "complete":
            completed(old,term)
            if reg.get("fingerprint") == fingerprint and stage != refresh:
                if stage == "freeze":
                    from .provenance import verify_inputs
                    if verify_inputs() != read(old/"result.json")["inputs"]:
                        raise ValueError("original inputs changed")
                resolved[stage] = old
                print(stage, "reused", old, flush=True)
                return old
            if stage == "historical":
                raise ValueError("historical performance already opened under another binding")
        if stage == "historical" and (old/"outcome-opened.json").exists():
            if reg.get("fingerprint") != fingerprint:
                raise ValueError("opened historical decisions belong to another frozen policy")
            recovery = old
        prior.append(dict(path=str(old),status=term["status"],reason=term.get("reason","refresh or changed binding"),
                          previous_fingerprint=reg.get("fingerprint"), changed_sources=[k for k,v in pins.items() if reg.get("sources",{}).get(k)!=v]))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(tempfile.mkdtemp(prefix=f"{stage}-{stamp}-",dir=OUT))
    write(path/"registered.json",dict(stage=stage,fingerprint=fingerprint,prior_attempts=prior,**evidence))
    wall,cpu = perf_counter(),process_time()
    def finish(status, **fields):
        write(path/"terminal.json",dict(status=status,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
              outputs={f.name:sha(f) for f in path.iterdir() if f.is_file()},**fields))
    try:
        if recovery is None:
            result = dispatch(stage,path,deps)
        else:
            from .study import summarize_saved
            marker = read(recovery/"outcome-opened.json")
            for name, digest in marker["saved_decisions"].items():
                if sha(recovery/name) != digest:
                    raise ValueError("original sealed decisions damaged " + name)
                os.link(recovery/name,path/name)
            result = summarize_saved(path,marker)
            result["recount_after_interruption"] = str(recovery)
        if pins != bindings(stage):
            raise ValueError("source changed during stage")
        write(path/"result.json",result)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc,(SystemExit,KeyboardInterrupt)) else "failed"
        reason = str(exc)
        write(path/"result.json",dict(status=status,error=type(exc).__name__,reason=reason,
              stage=stage,outcomes_opened=(path/"outcome-opened.json").exists()))
        finish(status,reason=reason)
        raise
    finish("complete")
    resolved[stage] = path
    print(stage,"complete",path,flush=True)
    return path


def seal(resolved):
    attempts = {}
    for p in sorted(OUT.iterdir()):
        if not p.is_dir() or not any(p.name.startswith(s+"-") for s in STAGES):
            continue
        if not (p/"terminal.json").is_file():
            attempts[p.name] = dict(status="incomplete",reason="missing terminal")
            continue
        term = read(p/"terminal.json")
        completed(p,term)
        attempts[p.name] = dict(status=term["status"],terminal_sha256=sha(p/"terminal.json"),outputs=term["outputs"])
    active = {s:str(resolved[s].relative_to(ROOT)) for s in STAGES}
    hist = [p for p in OUT.glob("historical-*") if (p/"outcome-opened.json").exists()]
    if len(hist) != 1:
        raise ValueError("historical openings " + str(len(hist)))
    result = read(resolved["report"]/"result.json")
    receipt = dict(stages=active, attempts=attempts, attempt_denominator=len(attempts), historical_runs=len(hist),
                   decision=result, report=str(resolved["report"]/"REPORT_KO.md"), report_sha256=sha(resolved["report"]/"REPORT_KO.md"))
    dest = OUT/"RECEIPT.json"
    if dest.exists() and read(dest) != receipt:
        dest = OUT/("RECEIPT-"+resolved["report"].name+".json")
    if not dest.exists():
        write(dest,receipt)
    elif read(dest) != receipt:
        raise ValueError("occupied campaign receipt")
    print("receipt",dest,sha(dest),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",nargs="?",choices=STAGES,default="report")
    parser.add_argument("--refresh",choices=("verify","cost","systems","tests","report"),
                        help="remeasure/recount the named stage using the original historical ledger")
    args = parser.parse_args()
    if args.stage == "dry-run":
        print(json.dumps(guarded_plan(),ensure_ascii=False))
        return
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        resolved = {}
        run(args.stage,resolved,args.refresh)
        if args.stage == "report":
            seal(resolved)


if __name__ == "__main__":
    main()
