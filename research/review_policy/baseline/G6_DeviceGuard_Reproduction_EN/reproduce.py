"""Verify published aggregates, or rebuild G6 E1–E5 from two original transaction archives."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source/deviceguard"
ROUTING = Path("research/g6_routing")
E4 = ROOT / "evidence/E4"
E5 = ROOT / "evidence/E5"
STAGES = ("e1", "e2", "e3", "e4", "e5")
IEEE = "4cc646da09d0a9b265983ffed775b1f9ee15af5266586df610e04d6adae0b829"
ECOM = "eb00e6c41cd830dbeff3acd77056aa1beb0861fc3f47109c49ccc5704ff749e2"
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "NUMEXPR_MAX_THREADS", "POLARS_MAX_THREADS", "VECLIB_MAXIMUM_THREADS")}
THREADS["PYTHONDONTWRITEBYTECODE"] = "1"


def sha(p):
    with Path(p).open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p, value):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def same(a, b, location="result"):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for key in a:
            same(a[key], b[key], f"{location}.{key}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{location}[{i}]")
    elif isinstance(a, float) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-10):
        return
    elif a != b:
        raise ValueError(f"Mismatch at {location}")


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if sha(ROOT / name) != expected:
            raise ValueError(f"Package integrity error: {name}")
    for path in (E4, E5):
        subprocess.run([sys.executable, "-B", path / "reproduce/check_bundle.py"], check=True)
    ref = SOURCE / ROUTING
    report = read(ref / "results.json")
    selected = report["all_request_policy_results"][report["selected_on_development"]]
    device = report["all_request_policy_results"]["device"]
    assert (device["FP"], device["FN"], selected["FP"], selected["FN"]) == (2425, 1620, 755, 1991)
    paired = read(ref / "e2_evidence.json")["comparison"]
    assert paired["original_ledger_arrays_verified"] == 83 and not paired["historical_matrix_matched"]
    ev = read(ref / "e3_history/evidence.json")
    local = ev["operating"]["shared_local14"]["roles"]["FINAL"]["operating"]["default"]
    assert [local[x] for x in ("flags", "TP", "loss")] == [1681, 533, 9548]
    print("PASS: bundle hashes and published E1, E2, E3, E4, E5 evidence.", flush=True)


OUTPUT_ROOTS = {
    "e1": ("data/e1_confirm", "data/e1_e2_input"),
    "e2": ("data/e2_rebuild", "data/e2_paired"),
    "e3": ("data/e3_history",),
    "e4": ("data/e4_capacity_validation/work",),
    "e5": ("E5",),
}
FIRST_EDITION = "d741522cb31340f9301d3f09b8086fffc6735a0e194497911a12f1ffc9582654"


def execution_digest():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    names = ("source/", "environment/", "evidence/E4/", "evidence/E5/")
    selected = [line for line in lines if line.split("  ", 1)[1].startswith(names)
                or line.split("  ", 1)[1] in {"reproduce.py", "clock_replay.py", "rebuild_tables.py"}]
    return hashlib.sha256("\\n".join(sorted(selected)).encode()).hexdigest()


def artifact_hashes(work, stage, recorded=None):
    roots = [work / path for path in OUTPUT_ROOTS[stage]]
    if recorded is None:
        files = []
        for root in roots:
            members = [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
            if not members:
                raise ValueError(f"No outputs found in {root}")
            files.extend(members)
    else:
        if not recorded:
            raise ValueError(f"Missing {stage} output inventory")
        files = [work / name for name in recorded]
        if any(not any(root in p.parents for root in roots) or ".." in p.parts for p in files):
            raise ValueError(f"Invalid {stage} receipt path")
    digests, by_real_path = {}, {}
    for p in sorted(files):
        key = p.relative_to(work).as_posix()
        if not p.is_file():
            raise ValueError(f"Missing output {key}")
        actual = p.resolve()
        if actual not in by_real_path:
            by_real_path[actual] = sha(p)
        digests[key] = by_real_path[actual]
        if recorded is not None and digests[key] != recorded[key]:
            raise ValueError(f"Changed output {key}")
    return digests


def preserve_outputs(work, stage):
    populated = [p for p in (work / name for name in OUTPUT_ROOTS[stage]) if p.exists() or p.is_symlink()]
    if populated:
        parent = work / "previous-outputs"
        parent.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix=stage + "-", dir=parent))
        for p in populated:
            dest = backup / p.relative_to(work)
            dest.parent.mkdir(parents=True, exist_ok=True)
            p.rename(dest)
        print(f"Preserved previous {stage.upper()} files at {backup}", flush=True)


def run(args):
    import fcntl

    work = args.work.expanduser().resolve()
    if work == ROOT or ROOT in work.parents:
        raise ValueError("Choose an output directory outside the reference package.")
    work.mkdir(parents=True, exist_ok=True)
    directory = os.open(work, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        run_locked(args, work)
    finally:
        os.close(directory)


def run_locked(args, work):
    ieee = args.ieee.expanduser().resolve()
    ecom = args.ecommerce.expanduser().resolve() if args.ecommerce else None
    last = STAGES.index(args.through)
    if last >= 3 and ecom is None:
        raise ValueError("--ecommerce is required for E4 and E5")
    for p, expected in [(ieee, IEEE)] + ([(ecom, ECOM)] if ecom else []):
        if sha(p) != expected:
            raise ValueError(f"Archive is not the frozen input: {p}")
    verify()
    manifest = sha(ROOT / "SHA256SUMS")
    code = execution_digest()
    state = work / "g6-reproduction.json"
    if state.exists():
        receipt = read(state)
        if receipt.get("execution_sha256") != code:
            if receipt.get("bundle") != FIRST_EDITION or "execution_sha256" in receipt:
                raise ValueError("This work directory belongs to a different implementation.")
            print("Rechecking first-edition results with artifact digests.", flush=True)
            receipt["stages"] = {}
        same(receipt["ieee_sha256"], IEEE, "IEEE input")
    else:
        if any(work.iterdir()):
            raise ValueError("Use an empty directory or an existing G6 reproduction directory.")
        receipt = {"ieee_sha256": IEEE, "stages": {}}
    receipt.update(bundle=manifest, execution_sha256=code)
    write(state, receipt)
    data = work / "data"
    repo = work / "repo"
    g = repo / ROUTING
    ref = SOURCE / ROUTING
    one = data / "e1_confirm"
    three = data / "e3_history"
    h = g / "e3_history"
    four = data / "e4_capacity_validation" / "work"
    five = work / "E5"
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    if not repo.exists():
        tmp_repo = Path(tempfile.mkdtemp(dir=work))
        shutil.copytree(SOURCE, tmp_repo, dirs_exist_ok=True)
        tmp_repo.rename(repo)
    # E3 writes a second copy of its new study next to verify_study.py.
    # The published reference is read from SOURCE and the new study under data/e3_history is recorded.
    generated_mirror = SOURCE / ROUTING / "e3_history/evidence.json"
    for src in SOURCE.rglob("*"):
        if src.is_file() and "__pycache__" not in src.parts and src != generated_mirror:
            dest = repo / src.relative_to(SOURCE)
            if not dest.is_file() or sha(src) != sha(dest):
                raise ValueError(f"Working source differs from the package: {dest}")
    for sub, p in [(Path("data/ieee-fraud-detection.zip"), ieee),
                   (Path("e4_capacity_validation/fraud-ecommerce.zip"), ecom)]:
        if p:
            dest = data / sub
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists():
                if dest.is_symlink():
                    dest.unlink()
                dest.symlink_to(p)
            elif dest.resolve() != p:
                if sha(dest) != sha(p):
                    raise ValueError(f"Different existing input at {dest}")
    env = dict(os.environ, **THREADS)
    env.update(G6_DATA=str(data), G6_REPO=str(SOURCE), G6_E4=str(four), G6_OUT=str(five / "results"))
    env.pop("PYTHONOPTIMIZE", None)

    def command(name, script, *items, python=None, extra=None):
        cmd = [str(python or sys.executable), "-B", str(script), *map(str, items)]
        path = logs / (name + ".log")
        print(f"Running {name}    {path}", flush=True)
        with path.open("w") as log:
            failed = subprocess.run(cmd, cwd=repo, env={**env, **(extra or {})}, stdout=log, stderr=subprocess.STDOUT)
        if failed.returncode:
            raise RuntimeError(f"{name}: exit {failed.returncode}\n" + path.read_text(errors="replace")[-2400:])

    def e1():
        one.mkdir(exist_ok=True, parents=True)
        out = one / "reproduced.json"
        command("e1_fit_replay", g / "run.py", "--archive", ieee, "--out", one, "--summary", out, "--frozen-clock", ref / "results.json")
        command("e1_verify", g / "verify.py", "--out", one, "--summary", out)
        original = read(ref / "results.json")
        new = read(out)
        for k in ("all_request_policy_results", "paired", "dev", "conversion", "inputs", "end_to_end_risk_quality", "final_ledger_sha256"):
            same(original[k], new[k], "E1." + k)
        # Downstream research code binds its freeze to the original compiler/Python version strings.
        # Keep the newly produced freeze and its summary intact. Bind a separate E2 input view
        # only after recomputing and matching every non-environment field.
        canonical = read(ref / "freeze.json")
        fresh = read(one / "freeze.json")
        meta = {k: [canonical.pop(k), fresh.pop(k)] for k in ("python", "compiler")}
        same(canonical, fresh, "E1.freeze")
        bound = data / "e1_e2_input"
        bound.mkdir(exist_ok=True)
        for f in one.iterdir():
            if f.is_file() and f.name != "freeze.json" and not (bound / f.name).exists():
                (bound / f.name).symlink_to(os.path.relpath(f, bound))
        shutil.copy2(ref / "freeze.json", bound / "freeze.json")
        return {"policies": len(new["all_request_policy_results"]), "final_ledger_sha256": new["final_ledger_sha256"], "environment_original_and_run": meta}

    def e2():
        rebuild = data / "e2_rebuild"
        py2 = args.legacy_python.expanduser().absolute() if args.legacy_python else None
        extra = {"PYTHONPATH": str(args.numpy2_path.expanduser().resolve())} if args.numpy2_path else {}
        versions = subprocess.check_output([str(py2 or sys.executable), "-c", "import numpy,polars;print(numpy.__version__,polars.__version__)"], text=True, env={**env, **extra}).strip()
        if versions != "2.2.6 1.44.1":
            raise ValueError("E2 staging requires NumPy 2.2.6 and Polars 1.44.1. Set --legacy-python.")
        if not (rebuild / "reconstruction.json").exists():
            stage = Path(tempfile.mkdtemp(prefix="e2-build-", dir=data))
            command("e2_legacy_encoder", g / "rebuild_v5_inputs.py", "--archive", ieee, "--out", stage, python=py2, extra=extra)
            stage.rename(rebuild)
        output = data / "e2_paired"
        command("e2_paired", g / "encoding_replay.py", "--e1", data / "e1_e2_input", "--rebuild", rebuild, "--out", output, "--budget-ablation")
        cmp = read(output / "comparison.json")
        same(read(ref / "e2_evidence.json")["comparison"], cmp, "E2")
        return {"compared_ledger_arrays": cmp["original_ledger_arrays_verified"], "rebuilt_matrix_sha256": cmp["rebuilt_matrix"], "historical_v5_sha_matched": cmp["historical_matrix_matched"]}

    def e3():
        ev = read(ref / "e3_history/evidence.json")
        options = ("--source", one, "--out", three)
        command("e3_fit", h / "fit_models.py", *options)
        assert sha(three / "scores.npz") == ev["evaluation"]["fit"]["score_sha256"]
        assert sha(three / "history.npy") == ev["evaluation"]["fit"]["history"]["array"]
        command("e3_simulate", ROOT / "clock_replay.py", "e3", "--code", h, "--reference", ref / "e3_history/evidence.json", *options)
        for name in ("controls", "equal_calls", "operating_points", "verify_study"):
            command("e3_" + name, h / (name + ".py"), *options, extra={"PYTHONPATH": os.pathsep.join((str(h), str(g)))})
        study = read(three / "study.json")
        for k in ("roles", "route_cuts", "route_choices"):
            same(ev["evaluation"][k], study["evaluation"][k], "E3." + k)
        same(ev["missing_key_exploratory"], study["missing_key_exploratory"], "E3.missing key")
        same(ev["equal_calls"]["roles"], study["equal_calls"]["roles"], "E3.equal_calls")
        same(ev["operating"]["architecture"], study["operating"]["architecture"], "E3.architecture")
        return {"policy_rows": study["verification"]["policy_rows_verified"], "scores_sha256": sha(three / "scores.npz"), "history_sha256": sha(three / "history.npy"), "local_cpu_times": "measured again on this host"}

    def e4():
        shutil.copytree(E4 / "reproduce", four, dirs_exist_ok=True)
        for item in ("native", "external"):
            command("e4_" + item, four / "evaluate_policies.py", item)
        command("e4_diagnostics", four / "verify_scores.py")
        command("e4_calibration", four / "calibration_sensitivity.py")
        command("e4_routing", ROOT / "clock_replay.py", "e4", "--code", four, "--reference", E4 / "data/routing.json")
        files = sorted((E4 / "data").glob("*.json"))
        for p in files:
            same(read(p), read(four / p.name), "E4." + p.stem)
        return {"aggregate_files_compared": [f.name for f in files]}

    def e5():
        shutil.copytree(E5 / "reproduce", five / "reproduce", dirs_exist_ok=True)
        for name in ("run_policies", "size_time", "relations", "official_workload", "followup", "boundary_caps", "tables", "followup_tables"):
            command("e5_" + name, five / "reproduce" / (name + ".py"))
        for p in sorted((E5 / "results").glob("*.json")):
            if p.stem == "previous_routing_reference":
                route = read(four / "routing.json")["roles"]["final"]
                item = read(p)
                same(item["base"], route["base"], p.name)
                for k, arm in item["history24_selective_positive"].items():
                    same(arm, route["clocks"][k]["arms"]["history24/selective/positive"], p.name)
                continue
            orig, new = read(p), read(five / "results" / p.name)
            if p.stem == "provenance":
                orig.pop("python")
                new.pop("python")
            same(orig, new, "E5." + p.stem)
        files = sorted((E5 / "tables").glob("*.csv"))
        for p in files:
            with p.open(newline="") as a, (five / "tables" / p.name).open(newline="") as b:
                orig, new = list(csv.reader(a)), list(csv.reader(b))
            if len(orig) != len(new):
                raise ValueError(f"Row count: {p.name}")
            for i, (row, other) in enumerate(zip(orig, new)):
                if len(row) != len(other):
                    raise ValueError(f"Column count: {p.name}:{i}")
                for x, y in zip(row, other):
                    if x == y:
                        continue
                    same(float(x), float(y), f"{p.name}:{i}")
        return {"new_aggregate_files": 7, "e4_reference_verified": True, "tables_compared": len(files)}

    for name, fn in zip(STAGES[:last+1], (e1, e2, e3, e4, e5)):
        previous = receipt["stages"].get(name)
        if previous is not None:
            try:
                artifact_hashes(work, name, previous.get("outputs_sha256", {}))
            except ValueError as exc:
                print(f"Rebuilding {name.upper()}: {exc}", flush=True)
                del receipt["stages"][name]
                write(state, receipt)
            else:
                print(f"Rechecked {name.upper()} output digests", flush=True)
                continue
        preserve_outputs(work, name)
        started = time.monotonic()
        details = fn()
        receipt["stages"][name] = dict(details, outputs_sha256=artifact_hashes(work, name),
                                       elapsed_seconds=round(time.monotonic() - started, 2))
        write(state, receipt)
        print("PASS " + name.upper(), flush=True)
    print(f"Verified through {args.through.upper()}. Receipt: {state}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("verify", help="verify all reference evidence without transaction data or third-party packages")
    cmd = sub.add_parser("run", help="rebuild and compare scientific outputs in an isolated directory")
    cmd.add_argument("--work", type=Path, required=True)
    cmd.add_argument("--ieee", type=Path, required=True)
    cmd.add_argument("--ecommerce", type=Path)
    cmd.add_argument("--through", choices=STAGES, default="e5")
    env_group = cmd.add_mutually_exclusive_group()
    env_group.add_argument("--legacy-python", type=Path, help="Python with NumPy 2.2.6 and Polars 1.44.1")
    env_group.add_argument("--numpy2-path", type=Path, help="isolated NumPy 2.2.6 overlay for the historical staging script")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run with Python assertions enabled.")
    verify() if args.action == "verify" else run(args)


if __name__ == "__main__":
    main()
