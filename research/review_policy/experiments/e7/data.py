"""Input construction. Reading a real binding is confined to explicit dispatch."""
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DAY, FIELDS, TEXT, Fold

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def binding(manifest, key):
    from .isolation import _active
    if _active.get() is not None:
        raise RuntimeError("Offline runner cannot resolve a real input")
    item = manifest["inputs"][key]
    path = Path(manifest["_base"]) / item["path"]
    if digest(path) != item["sha256"]:
        raise ValueError("Input binding changed: " + key)
    return path

def manifest_from(path):
    path = Path(path)
    spec = json.loads(path.read_bytes())
    spec["_base"] = str(path.resolve().parent)
    return spec

def read_table(path, member, columns=None):
    from .isolation import boundary
    boundary("real_transaction_loads")
    return decode_table(path,member,columns)

def decode_table(path,member,columns=None):
    kwargs = dict(usecols=columns, na_values=["", "nan", "NaN", "null", "NULL"])
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z, z.open(member) as stream:
            return pd.read_csv(stream, **kwargs)
    return pd.read_csv(path, **kwargs)

def ieee(path, official=False, linked=False, reader=None):
    columns = ["TransactionID","TransactionDT",*FIELDS]
    if not official:
        columns.append("isFraud")
    if linked:
        columns.extend(["label_observed_at","feedback_source"])
    # Keep recorded feedback when supplied even for historical replay.
    table=(reader or read_table)(path, "test_transaction.csv" if official else "train_transaction.csv",
                     lambda c:c in columns or (not official and c in {"label_observed_at","feedback_source"}))
    if set(columns)-set(table):
        raise ValueError("Missing required IEEE columns")
    df=table
    if official:
        df["isFraud"] = np.nan
    return ordered(df)

def ordered(df):
    df = df.sort_values(["TransactionDT","TransactionID"],kind="stable").reset_index(drop=True)
    if df.TransactionID.dtype.kind not in "iu" or df.TransactionID.isna().any() or df.TransactionID.duplicated().any() or not np.isfinite(df.TransactionDT).all():
        raise ValueError("Invalid or duplicate arrival identity")
    if not df.isFraud.dropna().isin([0,1]).all():
        raise ValueError("Outcome outside the binary contract")
    if "label_observed_at" in df and (df.label_observed_at < df.TransactionDT).any():
        raise ValueError("Feedback precedes arrival")
    return df

def eligible(df, when, lag):
    known = df.isFraud.notna().to_numpy()
    if "label_observed_at" in df:
        return known & (df.label_observed_at.to_numpy() < when)
    return known & (df.TransactionDT.to_numpy()//DAY < when//DAY-lag)

def mature_dates(df, when, lag):
    """Keep every available out-of-time arrival of a date in the same role."""
    days = df.TransactionDT.to_numpy() // DAY
    mature = eligible(df, when, lag)
    return ~np.isin(days, np.unique(days[~mature]))

def roles(dates):
    ordered_days = np.unique(dates)
    return [np.isin(dates, part) for part in np.split(ordered_days,
            [int(len(ordered_days)*x) for x in (.40,.75,.85)])]

def fixture():
    # Dense evaluation slivers and widely spaced warm-ups also exercise the 30-day release.
    rng = np.random.default_rng(307)
    days = np.repeat(np.arange(245), 16)
    n = len(days)
    position = np.arange(n) % 16
    secs = (position//2)*9800
    x = pd.DataFrame({"TransactionDT": days*DAY+secs, "TransactionID":np.arange(n)+1000})
    risk = rng.random(n)
    for i,f in enumerate(FIELDS):
        vals = rng.integers(0,25,n)
        x[f] = (np.where(vals==0, None, np.char.add("c", vals.astype(str))) if f in TEXT
                else vals.astype(float))
    x["TransactionAmt"] = 1+100*risk
    x.loc[position==0,"dist1"] = np.nan
    x["isFraud"] = ((risk+.30*rng.random(n))>1.00).astype(int)
    # Partial first and last dates, including the split date.
    folds = tuple(Fold("early"+str(i+1),16*(16+i*10),16*(26+i*10),
                       16*(68+i*19)+2,16*(87+i*19)+2) for i in range(3))
    return ordered(x), folds, Fold("late",16*74,16*100,16*153+2,16*177+2), 16*161+7
