"""Ingestion, schema checks, leakage audit and strict temporal splitting."""
import hashlib
import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C

log = logging.getLogger("data_pipeline")


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    """Read the Kaggle CSV, validate the schema, rename to snake_case and add a transaction_id."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m src.fetch_data` (see README)")
    df = pd.read_csv(path)
    expected = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing columns: {missing}")
    if df[expected].isna().any().any():
        raise ValueError("unexpected missing values in raw data")
    if not set(df["Class"].unique()) <= {0, 1}:
        raise ValueError("Class must be binary")
    df = df.rename(columns={"Time": C.TIME_COL, "Amount": "amount", "Class": C.TARGET,
                            **{f"V{i}": f"v{i}" for i in range(1, 29)}})
    df = df.sort_values(C.TIME_COL, kind="stable").reset_index(drop=True)
    df.insert(0, C.ID_COL, [f"TXN{i:07d}" for i in range(len(df))])
    return df


def file_fingerprint(path=C.RAW_CSV) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def temporal_cutoffs(df: pd.DataFrame):
    horizon = float(df[C.TIME_COL].max())
    return C.TRAIN_FRAC * horizon, C.VAL_FRAC * horizon


def temporal_split(df: pd.DataFrame):
    """Strict time-cutoff split: train < t1 <= val < t2 <= test (no shuffling)."""
    t1, t2 = temporal_cutoffs(df)
    train = df[df[C.TIME_COL] < t1]
    val = df[(df[C.TIME_COL] >= t1) & (df[C.TIME_COL] < t2)]
    test = df[df[C.TIME_COL] >= t2]
    assert train[C.TIME_COL].max() < val[C.TIME_COL].min() <= val[C.TIME_COL].max() < test[C.TIME_COL].min()
    return train, val, test


def split_summary(train, val, test) -> dict:
    out = {}
    for name, d in [("train", train), ("val", val), ("test", test)]:
        out[name] = dict(rows=int(len(d)), frauds=int(d[C.TARGET].sum()),
                         fraud_rate_pct=round(100 * float(d[C.TARGET].mean()), 3),
                         start_h=round(float(d[C.TIME_COL].min()) / 3600, 2),
                         end_h=round(float(d[C.TIME_COL].max()) / 3600, 2))
    return out


def duplicate_overlap(train, val, test) -> dict:
    """Identical feature rows that appear in more than one partition would leak labels across the split."""
    cols = C.V_COLS + ["amount"]
    key = lambda d: set(map(tuple, d[cols].round(6).to_numpy()))
    out = {}
    for label, sel in [("all_rows", lambda d: d), ("fraud_rows", lambda d: d[d[C.TARGET] == 1])]:
        ktr, kva, kte = key(sel(train)), key(sel(val)), key(sel(test))
        out[label] = dict(train_val=len(ktr & kva), train_test=len(ktr & kte), val_test=len(kva & kte))
    return out


def leakage_audit(df: pd.DataFrame, train: pd.DataFrame, val=None, test=None) -> dict:
    """Explicit leakage audit: (1) forbidden columns never reach the feature list, (2) single-feature AUC
    screen flags suspiciously predictive columns (>= 0.99), (3) identifiers/time counter excluded, (4) exact-duplicate
    rows do not straddle partitions, (5) splits are time-ordered."""
    overlap = sorted(set(C.FEATURES) & set(C.FORBIDDEN_FEATURES))
    assert not overlap, f"forbidden columns in feature list: {overlap}"
    y = train[C.TARGET].to_numpy()
    screen = {}
    for col in C.RAW_NUMERIC:
        auc = roc_auc_score(y, train[col].to_numpy())
        screen[col] = round(float(max(auc, 1 - auc)), 4)
    flagged = {c: a for c, a in screen.items() if a >= 0.99}
    top = sorted(screen.items(), key=lambda kv: -kv[1])[:5]
    audit = dict(
        forbidden_overlap=overlap,
        top_single_feature_auc=top,
        suspicious_columns_dropped=sorted(flagged),
        excluded=[C.ID_COL, C.TIME_COL],
        exact_duplicate_rows_in_raw=int(df[C.V_COLS + ["amount", C.TIME_COL]].duplicated().sum()),
        notes=[
            "This public dataset ships no post-event columns (chargeback status etc.), so the audit's job is to "
            "prove nothing time- or label-derived is in the feature list and that partitions are disjoint in time and content.",
            "time_seconds (an ever-growing counter) is excluded; only hour_of_day is used.",
            "Scalers, imputers and winsorisation bounds are fitted on the train partition only.",
            "Hyper-parameters and the decision threshold are tuned on validation; test is scored once.",
        ],
    )
    if val is not None and test is not None:
        audit["duplicate_rows_across_partitions"] = duplicate_overlap(train, val, test)
    return audit


def dump_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
