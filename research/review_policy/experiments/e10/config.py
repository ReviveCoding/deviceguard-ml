"""Public protocol and input identities. Importing the plan opens no transactions."""
from e8.config import ROOT, SETTINGS

OUT = ROOT / "results/e10"
E9 = ROOT / "results/e9"
HISTORY = E9 / "historical-20261130T080610Z-hifz_9pm"
RECEIPT_SHA = "e84680a051b1ec4a2f71602caac30515846ceab4274fde404b9906beb3750d26"
LEDGER_SHA = "7ce0fc223d1afb59af2e92424b2d09086dce479edc9ce045525775eeb106fe43"
PROTOCOL_FILE = ROOT / "docs/E10_PROTOCOL_KO.md"

PROTOCOL = dict(
    inherited=SETTINGS, primary="R-C", recovery="R-H", engineering="H-H0",
    fallback="C first subject to private left; reserve, cap//10 extra; first failure in p,q,pc order",
    regular="all three E9 support checks and closed feature ranges; H and R accept without scoring",
    recovery_only="own eligible b>0, p,q ok, pc support/domain failure; compute E9 p,q. Strict 6*p_L-1 > 5*q_U",
    calibration=dict(history="own distinct approved AND declined recovery opportunities on complete dates in [d-28,d)",
        p="Feedback.at(current_id, midnight); arrival strictly earlier; actual availability <, simulated <= release",
        q="independent C spent before proposal + b <= completed day's independent C total",
        bins=[0,.10,.20,.40,.60,1], intervals="left closed; 1 included", min_observed=20, min_dates=3,
        common_draws=4000, seed=731, block="circular three within each contiguous segment; min(3,segment length)",
        date_axis="all complete days including zero proposals; no padding over a missing date",
        index_sha="sha256 little-endian int64 row-major, per-day NumPy default_rng seed 731",
        p_L="min(p, 2.5th percentile of paired daily sum(success)/sum(n), one-sided CP lower 97.5%)",
        q_U="max(q, 97.5th percentile of paired daily ratio, one-sided CP upper 97.5%)",
        zero_denominator={"p":0,"q":1}, missing="return C; keep bin, clock and threshold fixed"),
    inference=dict(loss="FP+5FN", utility="1000*(L_ref-L_new)/N = 1000*(6*delta_TP-delta_reviews)/N",
        population="all arrivals ledger; effects on complete-label common population; no unresolved hidden",
        intervals="calendar days merged within each window incl pooled split day; paired 4000 x block 3 seed 731",
        sensitivity=[1,7,"without 180","leave one date out"], references=["H-C","E9 V0-H0"]),
    costs=dict(unit_prices=None, minimum_operational_effect=None, machine="single CPU, one thread; same input and cache",
        repeats="one warmup each then three Latin rotations H0,H,R; compare actions to sealed ledgers",
        items="rare64 once per middle arrival; shared history use; separate cache, range, proba, state, fit, table, CPU",
        break_even="raw benefit / positive incremental units with other unit costs zero; 0 denominator undefined; "
                   "negative benefit requires measured savings at actual prices; extra labor only beyond FP+5FN"),
    verdict="development and final R-C U>0, pooled block3 lower>0, temporal/cap and independent recount pass. "
            "Recovery contribution judged separately by R-H interval and incremental cost. "
            "Hold C until one eligible frozen candidate passes a preregistered independent linked cohort.",
    candidate_selection_after_evaluation=False, independent_max=1, gpu=False)

STAGES = ("freeze", "dry-run", "synthetic", "equivalence", "historical", "verify", "cost", "systems", "tests", "report")


def dry_run():
    return dict(stages=STAGES, protocol=PROTOCOL, transaction_reads=0, writes=0, submissions=0)
