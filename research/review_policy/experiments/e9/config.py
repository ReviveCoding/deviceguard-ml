"""Frozen E9 contrasts and selection rules. No transaction I/O on import."""
from e8.config import ROOT, KO, DAY, LOOKBACK, SETTINGS

E8 = ROOT / "results/e8/slot-69b28b24932e55bd"
E8_INDEX = "e509c6c49b4ab7d2e382b7f82f70ca2ea04132baa521f72a9401879af25584fe"
E8_RESULT = "e1adaea6e30453654510fb870b538c311ed3656b5390ad77308d8d6b6449ff89"
ARMS = ("C", "B", "H0", "V0", "H1", "V1")
CONTRASTS = (("V1","C"), ("V0","H0"), ("V1","H1"), ("V1","V0"),
             ("H1","H0"), ("H0","B"), ("V0","C"), ("H0","C"),
             ("H1","C"), ("V0","B"), ("B","C"))
PROTOCOL = dict(e8=SETTINGS, arms=ARMS, primary="V1-C", contrasts=CONTRASTS,
    history="KO original OOF origin, complete raw arrival day, raw clock then ID; same-origin FIT/CAL only; "
            "rare64 screen labels mature by proposal; use archived fold scores and reconstruct missing warmup "
            "at original version. Exclude split origin dates and all dates overlapping the E8 stream including warmup. "
            "Prefer E8 recent positive-cap complete dates, fill oldest side to 28 distinct observed dates; "
            "empty eligible days count, actual gaps stay gaps. Before daily fit retain mature target rows only.",
    target="all past B nominations with b>0 and an actual b-th subsequent independent C, including B rejections",
    duplicates="unique source arrival IDs, no overlap with late IDs, one origin per complete date; "
               "repeat weights equal within target then equal targets within date",
    fallback="C priority, first non-ok in p,q,pc order; H accepts all valid, V strict E8 inequality",
    denominator="all assigned arrivals including failures and value rejects; no retrospective exclusions",
    calibration="available individual head predictions on each arm's own eligible proposals; score p against current label, "
                "q against b-th C existence and pc against its label, with accept/reject subsets and daily coverage",
    operating_prices=None, practical_minimum=None, historical_delta=0,
    costs="standalone rare history rows + successful head predictions; signed raw benefit divided by positive incremental calls",
    decision="both V1-C historical window U>0, pooled block3 lower>0 and all audits; "
             "one frozen candidate only on never-opened later linked outcomes with observation cutoff, "
             "selection bias plan, prices and effect fixed prospectively; otherwise retain C")
