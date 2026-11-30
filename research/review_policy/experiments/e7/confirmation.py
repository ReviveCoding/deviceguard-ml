"""Historical rules and recovery of a legacy rule from its published attempt."""
import json
from .recipes import EN,KO,SCHEDULES
from .stats import verdict
from .storage import file_hash

def historical(schedule,delta,dev,final,pooled,lower,invariants):
    import math
    if schedule not in SCHEDULES or not math.isfinite(delta) or delta<0:
        raise ValueError("Invalid historical research definition")
    key="KO_historical" if schedule==KO else "EN_historical"
    both=verdict(dev,final,pooled,lower,invariants,delta)
    return dict(schedule=schedule,criterion=key,historical_delta=delta,dev=dev,final=final,
                pooled=pooled,lower=lower,invariants=bool(invariants),passed=both[key])

def evaluate_history(recipe,expected=None):
    info=recipe["info"]
    basis=info.get("historical_basis")
    schedule=info.get("schedule")
    if expected is not None and schedule is not None and schedule!=expected:
        raise ValueError("Mixed historical research schedules")
    if not basis or schedule not in SCHEDULES:
        return False,"historical_evidence_unavailable"
    if basis.get("schedule")!=schedule:
        raise ValueError("Mixed recipe and historical evidence")
    actual=historical(schedule,basis["historical_delta"],basis["dev"],basis["final"],basis["pooled"],
                      basis["lower"],basis["invariants"])
    if actual!=basis or info.get("historical_finalist")!=actual["passed"]:
        raise ValueError("Historical decision disagrees with its rule")
    return actual["passed"],"historical_pass" if actual["passed"] else "historical_rule_failed"

def restore(recipe,path,bound_schedule=None):
    """Legacy booleans alone cannot certify a study. Verify sibling receipts and hashes."""
    info=recipe["info"]
    if bound_schedule and info.get("schedule") not in (None,bound_schedule):
        raise ValueError("Mixed recipe binding")
    root=path.parent
    files=("start.json","result.json","independent.json")
    if not all((root/k).is_file() for k in (*files,"terminal.json")):
        return {**recipe,"info":{**info,"historical_basis":None}}
    read=lambda k:json.loads((root/k).read_bytes())
    term=read("terminal.json")
    if (term["status"]!="complete" or
            any(file_hash(root/k)!=term["outputs"].get(k) for k in (*files,path.name))):
        raise ValueError("Historical artifact digest mismatch")
    start=read("start.json")
    schedule={"research":EN,"research-ko":KO}.get(start["stage"])
    lag=str(recipe["lag"])
    if (start["mode"]!="run" or schedule is None or info.get("schedule",schedule)!=schedule
            or bound_schedule not in (None,schedule)):
        raise ValueError("Mixed research artifact or configuration")
    hold={**recipe,"info":{**info,"schedule":schedule,"historical_basis":None}}
    result=read("result.json").get(lag,{})
    if not {"recipe","lag","schedule"}<=result.keys():
        return hold
    if (result["schedule"]!=schedule or result["recipe"]!=recipe["recipe"] or result["lag"]!=recipe["lag"]):
        raise ValueError("Mixed research artifact or configuration")
    windows=result.get("windows")
    if (not windows or not all("U" in windows.get(k,{}) for k in ("dev","final","pooled"))
            or not read("independent.json").get(lag,{}).get("verified")):
        return hold
    pooled=windows["pooled"]
    delta=start.get("settings_overrides",{}).get("historical_delta",0.)
    if result.get("historical_delta",delta)!=delta:
        raise ValueError("Mixed historical effect threshold")
    basis=historical(schedule,delta,windows["dev"]["U"],windows["final"]["U"],
                     pooled["U"],pooled.get("intervals",{}).get("3",[None])[0],True)
    if basis["criterion"] not in result.get("decision",{}):
        return hold
    if result["decision"][basis["criterion"]]!=basis["passed"]:
        raise ValueError("Historical aggregate conflicts with frozen criterion")
    if info.get("historical_basis") is not None and info["historical_basis"]!=basis:
        raise ValueError("Historical basis differs from its published result")
    return {**recipe,"info":{**info,"schedule":schedule,"historical_basis":basis,"historical_finalist":basis["passed"]}}
