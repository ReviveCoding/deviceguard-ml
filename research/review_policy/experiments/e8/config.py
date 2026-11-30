"""E8 preregistration, including the selection-independent data contracts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DAY = 86400
FLOOR = 1 / 6
LAG = 7
LOOKBACK = 28
SUPPORT = {"p": (20, 2, 2), "q": (20, 3, 2), "pc": (12, 3, 2)}
PARENTS = {
    "parity": ("20261128T082655Z-fki4b_6j", "0bbe4e954dab52dd0f5494828c5fe0775615201606959949b3a570c4bf2cadae"),
    "research": ("20261128T083254Z-r69a64u6", "83957cb8cc7ab9429b53261cd4c65d8f9edfd2868fd010824e68166146280939"),
    "research-ko": ("20261128T100103Z-t0pq10fd", "60c5877c6f0a2a9c11fced51b13da2627cc067938f8664f07656e2b9f4e59320"),
}
KO = ROOT / "results/e7" / PARENTS["research-ko"][0]
LEDGER_SHA = "a7359e13fa9eaeaa4f370e6f5af83c3124e8548b7a754f3a95486371898daec3"
B_SHA = "3fb6c8e5f24c8ff7a2cb37b8a40bf391f6aa9b86fdc987785b4f77b8663ebf2e"
SETTINGS = dict(lag=LAG, days=LOOKBACK, reserve_days=7, rate=.034, extra_divisor=10,
    band=[.05,FLOOR], quantile=.95, method="higher", reserve_order_descending=2,
    support_unique_days_each_class=SUPPORT, weighting="equal day, equal target ID within day, equal repeat within target; total weight = distinct targets",
    scale="weighted FIT mean and standard deviation", domain="closed marginal FIT min/max; undefined or extrapolated input returns C",
    p_input="frozen out-of-time rare64 probability, all mid-band positive-cap arrivals",
    state_inputs=["second/86400","left/cap","prior_C_spent/cap","prior_C_spent/cap - previous complete days median before same second"],
    models="daily L2 logistic C=1 lbfgs tol=1e-4 max_iter=300", seed=307,
    criterion="strict 6p-1 > q*(6pc-1)", loss="FP+5FN", delta=0,
    historical="both late U>0 and pooled 3-day lower>0 and invariants",
    bootstrap=dict(blocks=[1,3,7],draws=4000,seed=731), reference_B=B_SHA,
    confirmation="requires historical eligibility and unused later outcome-linked registered stream with feedback cutoff, costs and target effect fixed before evaluation",
    physical_cost="one prediction per row/head; training and diagnostic q calls separate")
