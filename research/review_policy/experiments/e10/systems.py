"""Reconcile the project-owned receipts, connected inputs and external collection contract."""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path

from e8.config import ROOT
from e8.runner import read, sha, write
from e9.systems import EXPORT, FOLLOW, PARITY

E9 = ROOT / "results/e9"
INDEX_SHA = "e84680a051b1ec4a2f71602caac30515846ceab4274fde404b9906beb3750d26"
E7 = PARITY.parent
OFFICIAL = E7 / "20261128T151452Z-wn41rqo8"
EXTERNAL = E7 / "20261128T151453Z-v7x1v_1w"
JOB = "G6-E7-parity"
DEVICE_FIELDS = {"fixture_id", "export_sha256", "device", "os_version", "margin",
                 "action", "elapsed_ms", "scope"}
HANDOFF = {
    "grain": "one arrival per unique transaction_id, ordered by (arrival_time, transaction_id)",
    "decision_fields": ["transaction_id", "arrival_time", "p", "q", "p_model_version",
                        "q_model_version", "slots_before", "C_requests_before", "C_request_ordinal",
                        "daily_cap", "complete_day", "selection_reason", "review_action"],
    "feedback_fields": ["fraud_label", "label_available_at", "feedback_source",
                        "inclusion_probability", "review_started_at", "review_completed_at",
                        "review_time_seconds", "review_cost", "cost_currency"],
    "clock": "p/q are stored as available at arrival. Read a recorded label only before the day-open fit. "
             "Use a simulated 7-day release at or before the fit. Record the final feedback cutoff.",
    "target_join": "within the same calendar day, join ordinal C_requests_before + slots_before "
                   "to the strictly subsequent independent C review ordered by time and ID. "
                   "Absent target gives q=0 only on a certified complete day.",
    "nulls": "Retain unchecked scores with model/check status, missing label/time/cost, "
             "no review, unknown future demand and censored days as explicit values.",
    "prospective_contract": {
        "arrival_metadata": {"path": "arrival-only CSV relative to contract", "sha256": "custodian SHA-256"},
        "arrival_columns_for_intake": ["transaction_id", "arrival_time", "inclusion_probability"],
        "outcome_binding": {"path": "separate sealed outcome asset", "sha256": "custodian SHA-256"},
        "unseen_outcomes": "boolean declaration from the custodian",
        "observation_method_unreviewed": "independent ascertainment or documented sampling method",
        "feedback_cutoff": "finite timestamp on the common arrival and availability clock",
        "minimum_net_value": "prespecified operational minimum in loss units per 1,000 arrivals",
        "marginal_prices": "real marginal resource and labor prices, net of costs included in FP+5FN",
        "cost_unit": "currency or conversion to the agreed loss unit",
    },
}

RESUME_PREFIX = 'PYTHONPATH=experiments "${G6_MAIN_PYTHON:-$HOME/g6/envs/main/bin/python}" -B -m e10.systems'


def verified_attempt(path, stage, expected=None):
    marker = path / "terminal.json"
    if expected and sha(marker) != expected:
        raise ValueError(f"{stage} terminal digest changed")
    term = read(marker)
    for name, digest in term["outputs"].items():
        if sha(path / name) != digest:
            raise ValueError(f"{stage} output digest changed: {name}")
    if term["status"] != "complete":
        raise ValueError(f"{stage} terminal is {term['status']}")
    if path.parent == E7:
        start = read(path / "start.json")
        if start["mode"] != "run" or start["stage"] != stage:
            raise ValueError(f"{stage} execution identity")
    return {"path": str(path), "terminal_sha256": sha(marker),
            "result_sha256": term["outputs"]["result.json"]}


def e9_reference():
    if sha(E9 / "RECEIPT.json") != INDEX_SHA:
        raise ValueError("E9 campaign identity")
    campaign = read(E9 / "RECEIPT.json")
    [(directory, item)] = [(k, v) for k, v in campaign["attempts"].items() if k.startswith("systems-")]
    ref = verified_attempt(E9 / directory, "systems", item["terminal_sha256"])
    return ref, read(E9 / directory / "result.json")


def manager():
    """Read only the control plane's public configuration, latest snapshot and published receipts."""
    _, old = e9_reference()
    marker = PARITY / "terminal.json"
    published = verified_attempt(PARITY, "parity", old["manager"]["handoff"]["success_sha256"])
    start = read(PARITY / "start.json")
    handoff = old["manager"]["handoff"].copy()
    if (handoff["expected_head"] != start["environment"]["values"]["git_head"]
            or handoff["source_job"] != JOB or Path(handoff["success_marker"]).parts[-4:] != marker.parts[-4:]):
        raise ValueError("Parity handoff changed")
    if not all(os.environ.get(key) for key in ("G6_CONTROL_STATE", "G6_CONTROL_ADMIN")):
        return dict(published_parity=published, handoff=handoff, current_interface={},
                    linked_receipts=[], changes=0, parity_reruns=0,
                    status="control directories not configured")
    state = Path(os.environ["G6_CONTROL_STATE"]).resolve(strict=True)
    admin = Path(os.environ["G6_CONTROL_ADMIN"]).resolve(strict=True)
    sources = [admin / "Execution_Manager_v2_2/scheduler.py", admin / "Execution_Manager/manager.py"]
    interfaces = {}
    for source in sources:
        if not source.exists():
            continue
        code = source.read_text()
        tree = ast.parse(code)
        entrypoint = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        retired = (len(entrypoint.body) == 2 and "shared execution was retired" in ast.unparse(entrypoint.body[0])
                   and isinstance(entrypoint.body[-1], ast.Return)
                   and ast.literal_eval(entrypoint.body[-1].value) == 78)
        if not retired:
            raise ValueError(f"Manager API changed; inspect documented existing-result adoption at {source}")
        interfaces[str(source)] = {"sha256": sha(source), "main_exit_code": 78, "retired": retired}
    queue_path = admin / "Execution_Manager/EXPERIMENT_QUEUE.json"
    queue = read(queue_path) if queue_path.exists() else None
    jobs = queue["jobs"] if isinstance(queue, dict) else queue or []
    registration = next((r for r in jobs if r["id"] == JOB), None)
    latest_path = state / "latest.json"

    def snapshot():
        latest = read(latest_path) if latest_path.exists() else {}
        return latest.get("at"), [j for j in latest.get("jobs", []) if j.get("job") == JOB]

    observed, before = snapshot()
    linked = []
    for root in [state, state.parent]:
        for file in (root / "receipts").glob("*.json"):
            entry = read(file)
            if entry.get("job_id", entry.get("job")) == JOB:
                matched = (entry.get("head") == handoff["expected_head"] and entry.get("status") == "complete"
                           and entry.get("success_marker") == str(marker)
                           and entry.get("success_sha256") == published["terminal_sha256"])
                linked.append({"receipt": str(file), "matched": matched, "sha256": sha(file)})
    after_clock, after = snapshot()
    policy_file = state / "effective_policy.json"
    return dict(before=before, after=after, sampled_plan_at=observed, final_plan_at=after_clock,
                current_interface=interfaces, manager_retired=bool(interfaces),
                current_manager_enabled=read(policy_file)["enabled"] if policy_file.is_file() else None,
                queue_source=str(queue_path), queue_sha256=sha(queue_path) if queue is not None else None,
                queue_entry=registration, published_parity=published, existing_result_import=False,
                linked_receipts=linked, changes=0, parity_reruns=0, handoff=handoff)


def roots():
    extra = [Path(p).expanduser().resolve(strict=True) for p in
             os.environ.get("G6_E10_EVIDENCE_DIRS", "").split(os.pathsep) if p]
    return list(dict.fromkeys([E7, ROOT / "data", ROOT / "docs", *extra]))


def discovery():
    """Read filenames and CSV headers only. Keep external outcomes sealed."""
    traces, possible, file_counts, metadata_files, errors = [], [], {}, [], []
    count = 0
    for root in roots():
        if not root.is_dir():
            file_counts[str(root)] = None
            continue
        files_seen = 0
        for folder, sub, files in os.walk(root, onerror=lambda e: errors.append(str(e.filename))):
            sub[:] = sorted(d for d in sub if not d.startswith("."))
            for name in sorted(files):
                files_seen += 1
                p = Path(folder) / name
                if name.lower().endswith(".json") and (
                        p.name in ("DATA_MANIFEST.json", "E7_INPUTS.json")
                        or any(s in name.lower() for s in ("e10_intake", "sealed_cohort", "prospective_manifest"))):
                    metadata_files.append(p)
                if p.suffix.lower() != ".csv":
                    continue
                count += 1
                with p.open(encoding="utf-8-sig", errors="replace") as stream:
                    header = set(next(csv.reader([stream.readline(65536)]), []))
                if DEVICE_FIELDS <= header:
                    traces.append(p)
                if (header & {"transaction_id", "TransactionID"} and header & {"arrival_time", "TransactionDT"}
                        and header & {"label_available_at", "label_observed_at"}
                        and header & {"inclusion_probability", "feedback_source"}):
                    possible.append(str(p))
        file_counts[str(root)] = files_seen
    return {"csv_headers_checked": count, "files_by_root": file_counts, "inaccessible": errors,
            "prospective_header_candidates": possible, "metadata_files": sorted(set(metadata_files))}, traces


def device_checks(old, candidates):
    import pandas as pd
    from e7.deployment import device_recount, native_check

    fixture_path = FOLLOW / "fixtures.csv"
    meta = read(EXPORT / "export.json")
    native_spec = read(FOLLOW / "native-input.json")
    export_ref = verified_attempt(EXPORT, "export")
    for key, p, digest in [("fixtures", fixture_path, old["fixture_sha256"]),
                           ("export", EXPORT / "export.json", old["export_sha256"])]:
        if sha(p) != native_spec["inputs"][key]["sha256"] or sha(p) != digest:
            raise ValueError(f"E9 {key} binding mismatch")
    fixtures = pd.read_csv(fixture_path)
    if meta["arm"] != native_spec["scorer"] or meta["arm"] != "S2" or fixtures.fixture_id.nunique() != len(fixtures) or len(fixtures) != 256:
        raise ValueError("Native fixture cohort or model version differs from E9")
    native = {"status": "requires compatible macOS Core ML runtime", "observations": 0}
    if platform.system() == "Darwin":
        try:
            native = dict(native_check(EXPORT, fixtures), status="complete")
        except (ImportError, RuntimeError) as exc:
            native = {"status": "compatible host runtime unavailable", "observations": 0, "reason": str(exc)}

    matched, rejected, seen = [], [], set()
    for file in sorted(set(candidates)):
        digest = sha(file)
        if digest in seen:
            rejected.append({"path": str(file), "reason": "duplicate trace digest"})
            continue
        frame = pd.read_csv(file)
        seen.add(digest)
        if set(frame.export_sha256) != {old["export_sha256"]} or set(frame.fixture_id) != set(fixtures.fixture_id):
            rejected.append({"path": str(file), "rows": len(frame), "reason": "export digest or fixture IDs differ"})
            continue
        try:
            check = device_recount(EXPORT, fixtures, frame)
        except ValueError as exc:
            rejected.append({"path": str(file), "rows": len(frame), "reason": str(exc)})
            continue
        matched.append({"path": str(file), "sha256": digest, "result": check})
    return dict(native=native, device=matched, device_observations=sum(d["result"]["rows"] for d in matched),
                trace_candidates=len(set(candidates)), rejected_traces=rejected, export_attempt=export_ref,
                trace_required_fields=sorted(DEVICE_FIELDS), required_scope="raw_features_to_action",
                fixture_rows=len(fixtures), fixture_sha256=sha(fixture_path), export_sha256=sha(EXPORT / "export.json"))


def population(registry, headers):
    official = verified_attempt(OFFICIAL, "official", "56b329f26ce419d8d16af727f418bf6c631c1e0306578cf53ad118936f833c22")
    external = verified_attempt(EXTERNAL, "external", "d5a9b2f2768f088716e367f6bd76094e9ceda957d93f6fb889367d145959b071")
    spec = read(ROOT / "docs/E7_INPUTS.json")
    raw = (ROOT / "docs" / spec["inputs"]["ieee"]["path"]).resolve()
    import zipfile
    with zipfile.ZipFile(raw) as archive, archive.open("test_transaction.csv") as src:
        names = next(csv.reader([src.readline(65536).decode("utf-8-sig")]))
    old_official = read(OFFICIAL / "result.json")
    prior = read(EXTERNAL / "result.json")["7"]["outcomes"]
    if (sha(raw) != spec["inputs"]["ieee"]["sha256"] or "isFraud" in names or old_official["U"] is not None
            or old_official["rows"] != 485866 or prior["N"] != 30583):
        raise ValueError("Changed official or previously used transfer cohort")
    registrations = []
    checks = {}
    for path in sorted(set(registry) | {ROOT / "DATA_MANIFEST.json", ROOT / "docs/E7_INPUTS.json"}):
        obj = read(path)
        checks[str(path)] = sha(path)
        if not isinstance(obj, dict):
            registrations.append({"source": str(path), "reason": "unclassified registration"})
            continue
        if (obj.get("sealed_evaluation") or "linked" in obj.get("inputs", {}) or
                (obj.get("arrival_metadata") and obj.get("outcome_binding"))):
            registrations.append({"source": str(path), "reason": "requires prospective metadata inspection"})
    return dict(official_rows=old_official["rows"], official_outcomes=0, official_excluded_reason="unlabeled",
                external_reused_rows=prior["N"], external_known_labels=prior["N"] - prior["unknown"],
                external_excluded_reason="previous E7 historical transfer evaluation",
                official_receipt=official, external_receipt=external,
                historical_uses=["E7", "E8", "E9"], registered=registrations, prospective_headers=headers,
                registry_sha256=checks, eligibility_status="metadata review required" if registrations or headers else "no registered future cohort",
                eligible_rows=0, independent_runs=0, outcome_files_opened=0,
                missing=["previously unused arrival and outcome linkage, disjoint time and IDs",
                         "feedback cutoff, ascertainment and inclusion probabilities for unreviewed arrivals",
                         "actual marginal costs, review duration and prespecified minimum net value"])


def run(path, deps):
    reference, old = e9_reference()
    scan, traces = discovery()
    registry = scan.pop("metadata_files")
    if os.environ.get("G6_DEVICE_TRACE"):
        trace = Path(os.environ["G6_DEVICE_TRACE"]).resolve(strict=True)
        traces.append(trace)
    independent = population(registry, scan["prospective_header_candidates"])
    if independent["registered"] or independent["prospective_headers"]:
        # New evidence must be classified with its custodian before any labels can be read.
        independent["eligible_rows"] = None
    results = device_checks(old, traces)
    resume = dict(old["resume"])
    resume["manager"] = [RESUME_PREFIX + " manager"]
    resume["independent"] = [RESUME_PREFIX + ' intake --contract "${G6_E10_INTAKE:?set to collection contract JSON}"'
                             + ' --out "${G6_E10_METADATA_RECEIPT:?set to new private receipt path}"']
    independent["resume"] = resume["independent"]
    return dict(host=platform.platform(), e9_systems=reference, independent=independent,
                handoff=HANDOFF, resume=resume, manager=manager(), **scan, **results)


def intake(contract_path, out):
    """Freeze prospective collection evidence using arrival metadata and a sealed-label digest."""
    import pandas as pd
    import zipfile

    spec = read(contract_path)
    binding = spec["arrival_metadata"]
    metadata = (contract_path.parent / binding["path"]).resolve()
    if sha(metadata) != binding["sha256"]:
        raise ValueError("Arrival metadata digest differs from collection contract")
    outcome = spec["outcome_binding"]
    if (len(bytes.fromhex(outcome["sha256"])) != hashlib.sha256().digest_size or not outcome["path"]
            or (contract_path.parent / outcome["path"]).resolve() == metadata):
        raise ValueError("Provide a separate sealed outcome binding with its custodian-supplied SHA-256")
    if spec.get("unseen_outcomes") is not True or not spec.get("observation_method_unreviewed"):
        raise ValueError("Missing prior-use or unreviewed ascertainment evidence")
    cutoff = float(spec["feedback_cutoff"])
    value = float(spec["minimum_net_value"])
    prices = spec["marginal_prices"]
    if not prices or not spec.get("cost_unit") or not math.isfinite(cutoff) or not math.isfinite(value) or value < 0 or any(
            not math.isfinite(float(price)) or float(price) < 0 for price in prices.values()):
        raise ValueError("Incomplete feedback cutoff, real prices or minimum net value")
    with metadata.open(encoding="utf-8-sig") as src:
        header = set(next(csv.reader(src)))
    if {"fraud_label", "label", "isFraud", "observed_label", "outcome"} & header:
        raise ValueError("Keep prospective outcome values in the sealed binding")
    cols = ["transaction_id", "arrival_time", "inclusion_probability"]
    arrivals = pd.read_csv(metadata, usecols=cols)
    ids = arrivals.transaction_id
    times = arrivals.arrival_time
    odds = arrivals.inclusion_probability
    if (not len(ids) or ids.dtype.kind not in "iu" or ids.duplicated().any() or ids.isna().any()
            or not times.map(math.isfinite).all() or not (times <= cutoff).all()
            or odds.isna().any() or not ((odds > 0) & (odds <= 1)).all()):
        raise ValueError("Prospective cohort has invalid IDs, clock, cutoff or inclusion probabilities")
    ref = read(ROOT / "docs/E7_INPUTS.json")["inputs"]["ieee"]
    archive = (ROOT / "docs" / ref["path"]).resolve()
    if sha(archive) != ref["sha256"]:
        raise ValueError("Prior historical population digest")
    with zipfile.ZipFile(archive) as z:
        prior_cohorts = []
        for member in ("train_transaction.csv", "test_transaction.csv"):
            with z.open(member) as stream:
                prior_cohorts.append(pd.read_csv(stream, usecols=["TransactionID", "TransactionDT"]))
    overlap = int(ids.isin(pd.concat([cohort.TransactionID for cohort in prior_cohorts])).sum())
    historical_end = max(int(cohort.TransactionDT.max()) for cohort in prior_cohorts)
    if overlap or times.min() <= historical_end:
        raise ValueError("Prospective arrival IDs or time overlap the historical population")
    receipt = dict(stage="prospective collection preflight", rows=len(ids), id_overlap=overlap,
                   prior_time_max=historical_end, arrival_min=float(times.min()), arrival_max=float(times.max()),
                   contract=spec, contract_sha256=sha(contract_path), arrival_metadata_sha256=sha(metadata),
                   sealed_outcome_sha256=outcome["sha256"], prior_archive_sha256=ref["sha256"],
                   qualification="require a passing frozen R historical receipt before independent confirmation",
                   label_files_opened=0, performance_comparisons=0)
    os.umask(0o077)
    write(out, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("manager", help="Recheck only the published parity and manager handoff")
    collect = commands.add_parser("intake", help="Check prospective arrival metadata while outcomes stay sealed")
    collect.add_argument("--contract", type=Path, required=True)
    collect.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "manager":
        print(json.dumps(manager(), indent=2))
    else:
        intake(args.contract, args.out)


if __name__ == "__main__":
    main()
