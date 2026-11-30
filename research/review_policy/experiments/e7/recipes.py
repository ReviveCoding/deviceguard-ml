"""Predeclared late menu. Every selectable name identifies a replayable policy."""
from dataclasses import dataclass
EN="EN_early_dates"
KO="KO_older_cal_policy"
SCHEDULES=(EN,KO)
@dataclass(frozen=True)
class Component:
    base: str="S0"
    correction: str="identity"
    allocation: bool=False
    post: bool=False

MENU={
    "S0":Component(),
    "score_only":Component("stand"),
    "gate_only":Component(correction="gate_directional"),
    "allocation_only":Component(allocation=True),
    "combined_identity":Component("stand","identity",True),
    "combined":Component("stand","gate_directional",True),
    "combined_post_map":Component("stand","gate_directional",True,True),
}
CORRECTORS=("gate_directional","gate_change","gate_no_change","gate_group","B_online",
            "cal_recent_platt","cal_global","cal_local")
for correction in CORRECTORS:
    if correction!="gate_directional":
        MENU[correction]=Component(correction=correction)
        MENU["combined_"+correction]=Component("stand",correction,True)
    MENU["allocated_"+correction]=Component("S0",correction,True)
DIAGNOSTICS=("gate_identity","gate_half","gate_replace","gate_shuffled","gate_clock","gate_volume",
             "gate_exposure","gate_pooled","residual_pooled","residual_group","cal_constant_shift",
             "cal_legacy_global","cal_legacy_local","boundary_pairwise")

def gate_input(method):
    return method.startswith("gate_") or method=="B_online"

def complexity(key):
    c=MENU[key]
    return int(c.base=="stand")+int(c.correction!="identity")+int(c.allocation)+int(c.post)

def admissibility(schedule,fit,recalibrate):
    if schedule not in SCHEDULES:
        raise ValueError("Unknown research schedule")
    reasons={}
    for key,c in MENU.items():
        trained=fit.get("combined_meta") if c.base=="stand" and fit["stand"]!="S0" else fit
        trained=trained or fit
        method=c.correction
        reason="eligible"
        if (c.post or method.startswith("cal_")) and not recalibrate:
            reason="calibration_trigger_closed"
        elif method=="B_online":
            if schedule!=KO:
                reason="KO_arrival_comparison_only"
            elif trained["entry"]["online"].model is None:
                reason="no_two_class_entry_fit"
        elif method.startswith("gate_"):
            gate=trained["gates"][method[5:]]
            if gate.beta is None:
                reason="insufficient_gate_fit"
            elif method=="gate_group" and not trained.get("group_training_support",0):
                reason="no_mature_group_history"
        reasons[key]=reason
    # A closed allocator or retained S0 can make two planned configurations identical.
    representatives={}
    for key in sorted(MENU,key=complexity):
        if reasons[key]!="eligible":
            continue
        c=MENU[key]
        signature=(fit["stand"] if c.base=="stand" else "S0",c.correction,c.post,
                   fit.get("allocator","C") if c.allocation else "C")
        first=representatives.setdefault(signature,key)
        if first!=key:
            reasons[key]="same_policy_as:"+first
    return reasons
