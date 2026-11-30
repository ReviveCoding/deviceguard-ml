"""Optional E3 relationship inputs, evaluated under the same FIT, CAL and quota."""
import importlib.util
from pathlib import Path
import numpy as np


def attach(frame):
    path=Path(__file__).resolve().parents[2]/"baseline/G6_DeviceGuard_Reproduction_EN/source/deviceguard/research/g6_routing/e3_history/history_inputs.py"
    spec=importlib.util.spec_from_file_location("released_g6_history",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    keys=[frame[f].fillna(-1).to_numpy() for f in ("card1","card2","addr1")]
    x,_,_=module.without_labels(frame.TransactionDT.to_numpy(),frame.TransactionAmt.to_numpy(),
                                *keys,(0,0))
    return frame.assign(**dict(zip(module.FEATURES,x.T)),history_available=np.isfinite(x[:,5]))

def columns(frame):
    return [k for k in frame if k.startswith("card_pair_")]
