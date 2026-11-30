"""Interpretable rule-based baseline (also the production fallback).

A small scorecard on the most fraud-indicative components.  Each rule is "feature below/above a
cut-off"; the cut-offs are the 0.5 / 99.5 % quantiles of the TRAINING partition for the features with the
highest single-feature AUC (see `fit_rules`, run inside train.py).  The result is frozen in DEFAULT_RULES so
the fallback needs no artifacts.  A transaction is flagged when >= FLAG_AT rules fire.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from .features import derive_basic_features

# (feature, direction, cut-off) -- frozen output of fit_rules(train); v14/v17/v12/v10/v3/v4 are the
# components whose extreme values most often accompany fraud in this dataset.
DEFAULT_RULES = [
    ("v14", "<", -4.0), ("v17", "<", -3.0), ("v12", "<", -3.5),
    ("v10", "<", -2.5), ("v3", "<", -3.0), ("v4", ">", 4.0),
]
FLAG_AT = 1   # chosen among {1,2,3} by validation cost (see train.py); fallback uses the same value


def fit_rules(train: pd.DataFrame, k: int = 6, q: float = 0.005):
    """Pick the k features with highest single-feature AUC and cut at the extreme quantile (train only)."""
    y = train[C.TARGET].to_numpy()
    scores = {c: roc_auc_score(y, train[c].to_numpy()) for c in C.V_COLS}
    top = sorted(scores, key=lambda c: -abs(scores[c] - 0.5))[:k]
    rules = []
    for c in top:
        if scores[c] < 0.5:     # fraud has LOW values
            rules.append((c, "<", float(round(train[c].quantile(q), 2))))
        else:
            rules.append((c, ">", float(round(train[c].quantile(1 - q), 2))))
    return rules


def rule_points(raw: pd.DataFrame, rules=None) -> pd.Series:
    rules = rules or DEFAULT_RULES
    f = derive_basic_features(raw)
    pts = np.zeros(len(f), dtype=int)
    for col, op, cut in rules:
        fired = (f[col] < cut) if op == "<" else (f[col] > cut)
        pts += fired.fillna(False).to_numpy().astype(int)
    return pd.Series(pts, index=raw.index)


def rule_score(raw: pd.DataFrame, rules=None) -> np.ndarray:
    """0..1 risk score (share of rules fired)."""
    return rule_points(raw, rules).to_numpy() / len(rules or DEFAULT_RULES)


def rule_flag(raw: pd.DataFrame, rules=None, flag_at=FLAG_AT) -> np.ndarray:
    return rule_points(raw, rules).to_numpy() >= flag_at
