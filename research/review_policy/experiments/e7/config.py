"""Preregistered IEEE row roles. Fixture schedules are explicitly distinct."""
from dataclasses import dataclass, asdict

DAY = 86400
FIELDS = "TransactionAmt ProductCD card1 card2 card3 card4 card5 card6 addr1 addr2 dist1 dist2 P_emaildomain R_emaildomain".split()
TEXT = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"}
NUMERIC = {"TransactionAmt", "dist1", "dist2"}
NOMINAL = [f for f in FIELDS if f not in NUMERIC]
HGB = dict(max_iter=110, learning_rate=.08, max_leaf_nodes=31, max_bins=128,
           min_samples_leaf=50, l2_regularization=5., early_stopping=False, random_state=307)
FLOOR = 1 / 6
ARMS = ("S0", "pooled", "S1", "S2", "perm307", "perm617", "perm911", "A1", "A2", "A3")
EXTRA = {"EN_quarter":4, "EN_half":2, "EN_full":1, "KO_fifth":5}
LAGS = (7, 30)
COSTS = [(w,c) for w in (2,5,10,20) for c in (0.,.1,.5)]

@dataclass(frozen=True)
class Fold:
    name: str
    fit_end: int
    cal_end: int
    start: int
    end: int

EARLY = (Fold("early1",88581,118108,177162,236216), Fold("early2",147635,177162,236216,295270),
         Fold("early3",206689,236216,295270,354324))
LATE = Fold("late",295270,354324,472432,590540)
SPLIT = 531486

def settings():
    from .recipes import MENU,DIAGNOSTICS
    return dict(frozen_menu={k:asdict(v) for k,v in MENU.items()},diagnostics_only=DIAGNOSTICS,
                historical_delta_default=0.,within_hour_prior_days=3,protocol="G6-E7-v1", folds=[asdict(f) for f in (*EARLY,LATE)], late_split=SPLIT,
                model=HGB, arms=ARMS, lags=LAGS, top_codes=16, extra_divisors=EXTRA,
                roles=[.40,.35,.10,.15], rate=.034, gate_ridge=.1, gate_seed=731,
                turnover_divisor=20, cap_days=7, score_days=3, residual_days=28, pseudo=100,
                bootstrap=dict(blocks=[3,1,7], draws=4000, seed=731), costs=COSTS,
                late_tests={"EN":"both >=0, pooled >0, lower >0", "KO":"both >0, lower >delta"},
                comparisons=dict(named_schedules=["EN_early_dates","KO_older_cal_policy"],
                      KO_representation=["S0 (A0)","A1","A2","A3"],nomination_budgets=EXTRA,
                      second_score_fractions=[1.,.5],demand=["C0","C1","C2","C3","C4"],
                      forecast_days=28,neighbors=5,lookaround_hours=2,error_ridge=.02,
                      positive_gap_grid=[.025,.05,.1],reserve_fraction=.1,release_reserve_hour=18,official_warmup=20825,
                      previous_scores_only=True,dated_fold_boundaries=True),
                actual_winner=None, independent_confirmation=None)


def validate(config):
    folds=config["folds"]
    for f in folds:
        if not 0<f["fit_end"]<f["cal_end"]<f["start"]<f["end"]:
            raise ValueError("Invalid chronological fold bounds")
    if (not folds[-1]["start"]<config["late_split"]<folds[-1]["end"] or
            abs(sum(config["roles"])-1)>1e-12 or any(d<1 for d in config["extra_divisors"].values())):
        raise ValueError("Invalid role, split or nomination budget")
