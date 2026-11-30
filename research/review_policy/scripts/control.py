"""G6 local command entry points, called by the Windows launcher through WSL."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "experiments")]
from g6_paths import locations, prepare_cache

PKG, DATA = locations()
RUN = DATA.parent
V5 = Path(os.environ.get("G6_V5_PYTHON", Path.home() / "g6/envs/v5/bin/python"))
RAW = ROOT / "data/raw"
CHECKS = ROOT / "results/verification"
MARKERS = {"same_day_rank_diagnostic": "G6DIAGNOSTIC", "model_mix": "G6BLEND",
           "rank_complement": "G6STRUCT", "calibration_maturity": "G6CALIB"}
INPUTS = {
    "data/raw/ieee-fraud-detection.zip": "4cc646da09d0a9b265983ffed775b1f9ee15af5266586df610e04d6adae0b829",
    "data/raw/fraud-ecommerce.zip": "eb00e6c41cd830dbeff3acd77056aa1beb0861fc3f47109c49ccc5704ff749e2",
    "baseline/G6_DeviceGuard_Reproduction_EN.zip": "4c1377dea57c9dd6d56734a2bcff3a27304f85953ec9b9bb4206c5bd65ca98ba",
    "docs/G6_DeviceGuard_Reproduction_EN.md": "2a2b7b1c789c48770d5f739c72d9f7b5c26c93cac50d83c237f090498da12da9",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Hard-link publication is atomic and refuses even a dangling symlink destination.
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
            temp = Path(f.name)
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, path)
    finally:
        if temp is not None:
            temp.unlink()


def staging(parent, prefix):
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="." + prefix + "-", dir=parent))


def private_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    if path.stat().st_mode & 0o077:
        raise PermissionError("Output filesystem did not enforce owner-only directory access")


def copy_private(source, destination):
    from e6 import private_opener
    with open(source, "rb") as src, open(destination, "xb", opener=private_opener) as dst:
        shutil.copyfileobj(src, dst)
    return destination


def publish(stage, target):
    """Reserve a new invocation directory exclusively, then expose complete artifacts."""
    target.mkdir()  # Never replace an occupied directory, including an empty one.
    destination = target / "artifacts"
    stage.rename(destination)
    return destination


def publish_report(name, result):
    stage = staging(CHECKS, name)
    dump(stage / (name + ".json"), result)
    return publish(stage, stage.with_name(stage.name[1:]))


def call(*args):
    return subprocess.run([sys.executable, "-B", *map(str, args)], check=True)


def read_json(path):
    return json.loads(path.read_bytes())


def check():
    from check_e6 import self_test
    from decision_ledger import verify_boundaries, verify_e1
    from importlib.metadata import version
    if sys.version_info[:2] != (3, 11) or not __debug__:
        raise RuntimeError("Use the pinned Python 3.11 launcher with assertions enabled")
    for rel, expected in INPUTS.items():
        if sha(ROOT / rel) != expected:
            raise ValueError(f"Different input at {rel}")
    for line in (PKG / "environment/requirements.txt").read_text().splitlines():
        if line.strip():
            name, expected = line.split("==")
            if version(name) != expected:
                raise ValueError(f"Unexpected version of {name}")
    legacy = subprocess.check_output([str(V5), "-B", "-c",
        "import numpy, polars; print(numpy.__version__, polars.__version__)"], text=True).strip()
    if legacy != "2.2.6 1.44.1":
        raise ValueError("Unexpected legacy environment")
    from g6_paths import PACKAGE_NAME
    import zipfile
    with zipfile.ZipFile(ROOT / "baseline" / (PACKAGE_NAME + ".zip")) as z:
        for member in z.namelist():
            if (PKG.parent / member).read_bytes() != z.read(member):
                raise ValueError("WSL reference differs from the frozen ZIP: " + member)
    call(PKG / "reproduce.py", "verify")
    # The published verifier checks each recorded output, including C inference libraries.
    sys.path.insert(0, str(PKG))
    import reproduce
    receipt = read_json(RUN / "g6-reproduction.json")
    if (set(receipt["stages"]) != set(reproduce.STAGES)
            or receipt["execution_sha256"] != reproduce.execution_digest()
            or receipt["bundle"] != sha(PKG / "SHA256SUMS")):
        raise ValueError("Incomplete or stale E1 to E5 baseline receipt")
    counts = {}
    for stage in reproduce.STAGES:
        hashes = receipt["stages"][stage]["outputs_sha256"]
        reproduce.artifact_hashes(RUN, stage, hashes)
        counts[stage] = len(hashes)
    link_count = 0
    for path in RUN.rglob("*"):
        if path.is_symlink():
            link_count += 1
            if not path.exists():
                raise ValueError(f"Broken link: {path}")
    accounting = dict(boundaries=verify_boundaries(),
                      e1=verify_e1(DATA / "e1_confirm/final_ledger.npz"))
    synthetic = self_test()
    result = dict(python=platform.python_version(), input_digests=INPUTS, stages=counts,
                  resolved_symlinks=link_count, synthetic_e6=synthetic, decision_ledger=accounting)
    publication = publish_report("readiness", result)
    print("Ready. E1-E5 outputs, pinned environments, and synthetic E6 checks passed.")
    return dict(result, publication=str(publication / "readiness.json"))


def diagnostics():
    outputs = staging(ROOT / "results/diagnostics", "diagnostics")
    report = {}
    for name, marker in MARKERS.items():
        proc = subprocess.run([sys.executable, "-B", str(ROOT / "analysis" / (name + ".py"))],
                              check=True, capture_output=True, text=True)
        payload = proc.stdout.strip().split(marker, 1)[-1]
        if marker not in proc.stdout or not payload.endswith("ENDG6"):
            raise ValueError(f"Missing result from {name}")
        result = json.loads(payload[:-5])
        ref = ROOT / "analysis/reference" / (name + ".json")
        if result != read_json(ref):
            raise ValueError(f"Result differs from reference in {name}")
        path = outputs / (name + ".json")
        dump(path, result)
        report[name] = {"reference_sha256": sha(ref), "new_sha256": sha(path),
                        "comparison": "all JSON values equal"}
        print("Reproduced " + name, flush=True)
    dump(outputs / "diagnostics.json", report)
    publish(outputs, outputs.with_name(outputs.name[1:]))


def publish_baseline():
    """Publish the regenerated 32 E4/E5 aggregate files plus raw-run evidence."""
    call(PKG / "audit_claims.py", "--run-root", RUN)
    four = DATA / "e4_capacity_validation/work"
    five = RUN / "E5"
    tables = staging(RUN.parent, "baseline-tables")
    call(PKG / "rebuild_tables.py", "--e4-data", four, "--e5-results", five / "results",
         "--out", tables)
    dest = staging(ROOT / "results/baseline", "baseline")
    inventory = {}
    for stage, kind, source in [("E4", "data", four), ("E4", "tables", tables),
                                ("E5", "results", five / "results"), ("E5", "tables", five / "tables")]:
        for ref in sorted((PKG / "evidence" / stage / kind).iterdir()):
            if ref.name == "previous_routing_reference.json":
                continue  # This control is checked separately by the released E5 runner.
            actual = source / ref.name
            digest = sha(actual)
            if digest != sha(ref):
                raise ValueError(f"Regenerated file differs from published file: {ref.name}")
            rel = Path(stage) / kind / ref.name
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(actual, out)
            if sha(out) != digest:
                raise ValueError(f"Copy mismatch: {rel}")
            inventory[rel.as_posix()] = digest
    if len(inventory) != 32:
        raise ValueError("The release expects 32 regenerated aggregate files")
    shutil.copyfile(RUN / "g6-reproduction.json", dest / "g6-reproduction.json")
    shutil.copyfile(tables / "e5_matched_dates.csv", dest / "e5_matched_dates.csv")
    for name, source in (("g6-reproduction.json", RUN / "g6-reproduction.json"),
                         ("e5_matched_dates.csv", tables / "e5_matched_dates.csv")):
        if sha(dest / name) != sha(source):
            raise ValueError(f"Copy mismatch: {name}")
    if len(list(p for p in dest.rglob("*") if p.is_file())) != 34:
        raise ValueError("Incomplete staged baseline export")
    dump(dest / "baseline-files.json", inventory)
    publish(dest, dest.with_name(dest.name[1:]))
    print("Published 32 byte-identical E4/E5 results with the E1-E5 receipt.")


CODE_PATHS = ("experiments/e6.py", "experiments/check_e6.py", "scripts/control.py",
              "experiments/decision_ledger.py", "experiments/review_routing.py",
              "scripts/start.sh", "analysis/g6_paths.py", "docs/E6_PROTOCOL.md",
              "DATA_MANIFEST.json")
ENV_ALLOWLIST = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "POLARS_MAX_THREADS", "PYTHONOPTIMIZE", "PYTHONDONTWRITEBYTECODE")


def source_hashes():
    return {rel: sha(ROOT / rel) for rel in CODE_PATHS}


def verify_sources(expected):
    if source_hashes() != expected:
        raise ValueError("Execution source/protocol/manifest changed during the attempt")


def capture_provenance():
    code = source_hashes()  # Before importing E6 or invoking its readiness tests.
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), *args], text=True,
                                       timeout=10).strip()

    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "polars"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    ram = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
           if hasattr(os, "sysconf") else None)
    return dict(
        captured_at=datetime.now(timezone.utc).isoformat(), code_and_protocol=code,
        git={"head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
             "status": git("status", "--porcelain", "--untracked-files=normal")},
        baseline_receipt_sha256=sha(RUN / "g6-reproduction.json"),
        input_digests=INPUTS, input_digest_scope="expected; readiness verifies before execution",
        frozen_manifest_sha256=sha(PKG / "SHA256SUMS"),
        package_lock_sha256=sha(PKG / "environment/requirements.txt"),
        python=platform.python_version(), packages=packages,
        environment={key: os.environ.get(key) for key in ENV_ALLOWLIST},
        hardware={"os": platform.system(), "kernel": platform.release(),
                  "machine": platform.machine(), "cpu": cpu, "cpu_count": os.cpu_count(),
                  "ram_bytes": ram, "gpu": "not used by E6"},
        paths={"project": str(ROOT.resolve()), "package": str(PKG.resolve()),
               "data": str(DATA.resolve()), "run": str(RUN.resolve()),
               "python": str(Path(sys.executable).resolve()), "legacy_python": str(V5.resolve())},
        model="frozen E3 14-field model and calibration; verified baseline receipt",
    )


def run_e6():
    # Registration is the attempt boundary. If storage cannot register an attempt,
    # execution never starts. Missing terminal.json means incomplete, including SIGKILL.
    attempts = ROOT / "results/e6-attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    tag = datetime.now(timezone.utc).strftime("e6-%Y%m%d-%H%M%SZ-")
    attempt = Path(tempfile.mkdtemp(prefix=tag, dir=attempts))
    work = Path(os.environ.get("G6_E6_WORK_ROOT", RUN.parent)) / attempt.name
    target = ROOT / "results/e6" / attempt.name
    pending = target.with_name("." + target.name + ".pending")
    stage = "registered"
    sequence = 0

    def record(status, **extra):
        nonlocal sequence
        dump(attempt / f"{sequence:02d}-{status}.json",
             dict(attempt=attempt.name, status=status, stage=stage,
                  time=datetime.now(timezone.utc).isoformat(), **extra))
        sequence += 1

    try:
        record("started", paths={"work": str(work), "pending": str(pending),
                                 "output": str(target / "artifacts")})
        stage = "preparation"
        record("stage")
        prepare_cache()
        stage = "provenance"
        record("stage")
        provenance = capture_provenance()
        from e6 import experiment, SEED, L2, LABEL_LAG_DAYS, BLOCK_DAYS, BOOTSTRAP_DRAWS
        provenance["configuration"] = dict(seed=SEED, l2=L2, label_lag_days=LABEL_LAG_DAYS,
            block_days=BLOCK_DAYS, bootstrap_draws=BOOTSTRAP_DRAWS,
            precision="input dtype preserved; optimizer initialized with NumPy float64")
        provenance["paths"].update(work=str(work), output=str(target / "artifacts"),
                                   attempt=str(attempt))
        dump(attempt / "provenance.json", provenance)
        verify_sources(provenance["code_and_protocol"])
        stage = "readiness"
        record("stage")
        record("verified", evidence=check())
        verify_sources(provenance["code_and_protocol"])
        stage = "execution"
        record("stage")
        private_directory(work)
        print("Starting the real E6 run. Working directory: " + str(work), flush=True)
        result = experiment(PKG, DATA, work)
        stage = "output_validation"
        record("stage")
        required = {"result.json", "daily.csv", "exchanges.csv", "residual.joblib", "decisions.npz"}
        if {p.name for p in work.iterdir()} != required:
            raise ValueError("Incomplete E6 output inventory")
        outputs = {name: sha(work / name) for name in sorted(required)}
        dump(work / "provenance.json", dict(provenance, outputs_sha256=outputs))
        transfer_hashes = dict(outputs, **{"provenance.json": sha(work / "provenance.json")})
        stage = "transfer"
        record("stage")
        target.parent.mkdir(parents=True, exist_ok=True)
        private_directory(pending)
        shutil.copytree(work, pending, dirs_exist_ok=True, copy_function=copy_private)
        if {p.name for p in pending.iterdir()} != set(transfer_hashes):
            raise ValueError("E6 transfer inventory mismatch")
        for name, digest in transfer_hashes.items():
            if sha(work / name) != digest or sha(pending / name) != digest:
                raise ValueError(f"E6 output transfer mismatch: {name}")
        verify_sources(provenance["code_and_protocol"])
        stage = "publication"
        record("stage")
        destination = publish(pending, target)
        dump(attempt / "terminal.json", dict(status="complete", stage=stage,
             output=str(destination), outputs_sha256=outputs,
             time=datetime.now(timezone.utc).isoformat()))
    except BaseException as error:
        try:
            dump(attempt / "terminal.json", dict(
                status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                stage=stage, exception_type=type(error).__name__,
                time=datetime.now(timezone.utc).isoformat()))
        except BaseException:
            # Receipt storage can itself fail. Keep the original error and partial files.
            pass
        raise
    print(f"Net frauds found at matched volume: {result['windows']['combined']['net_tp']:+d}")
    print("Completed. Results: " + str(destination))


def main():
    if sys.argv[1:2] == ["e8"]:
        from e8.runner import main as e8_main
        return e8_main(sys.argv[2:])
    if sys.argv[1:2] == ["e7"]:
        from e7.runner import main as e7_main
        return e7_main(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["check", "diagnostics", "baseline", "publish-baseline", "run"])
    args = ap.parse_args()
    if args.action == "run":
        run_e6()
        return
    prepare_cache()
    if args.action == "baseline":
        call(PKG / "reproduce.py", "run", "--ieee", RAW / "ieee-fraud-detection.zip",
             "--ecommerce", RAW / "fraud-ecommerce.zip", "--legacy-python", V5, "--work", RUN)
        publish_baseline()
    elif args.action == "publish-baseline":
        publish_baseline()
    elif args.action == "diagnostics":
        diagnostics()
    elif args.action == "check":
        check()


if __name__ == "__main__":
    main()
