"""Stateless feature derivation + the only *fitted* feature step (winsorisation bounds).

`derive_basic_features` has no learned state, so the rule-based fallback can use it even
when every model artifact is unavailable.  `TransactionFeatureBuilder` adds train-fitted
clipping bounds (fit on the training partition only -> no leakage).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config as C


def derive_basic_features(df: pd.DataFrame, bounds: dict | None = None, return_oor: bool = False):
    """Raw payload/frame -> model feature frame.  Missing columns become NaN, bad numbers NaN.

    With `bounds`, raw numerics are winsorised; `return_oor=True` also returns a boolean Series that is
    True where any feature fell outside its bounds before clipping (input-quality / drift signal).
    """
    raw = df.reindex(columns=C.RAW_NUMERIC)
    try:                                              # fast path: already numeric / numeric strings / None
        arr = raw.astype(float)
    except (ValueError, TypeError):                   # slow path: coerce junk to NaN column by column
        arr = raw.apply(pd.to_numeric, errors="coerce").astype(float)
    arr = arr.where(np.isfinite(arr))                 # +-inf -> NaN
    oor = pd.Series(False, index=df.index)
    if bounds:
        lo = pd.Series({c: bounds[c][0] for c in C.RAW_NUMERIC})
        hi = pd.Series({c: bounds[c][1] for c in C.RAW_NUMERIC})
        oor = ((arr < lo) | (arr > hi)).any(axis=1)
        arr = arr.clip(lower=lo, upper=hi, axis=1)
    out = arr.copy()
    out["log_amount"] = np.log1p(out["amount"].clip(lower=0))
    t = pd.to_numeric(df[C.TIME_COL], errors="coerce") if C.TIME_COL in df.columns else pd.Series(np.nan, index=df.index)
    out["hour_of_day"] = (t / 3600.0) % 24.0          # position in the 24 h cycle (dataset clock origin)
    out = out[C.FEATURES]
    return (out, oor) if return_oor else out


class TransactionFeatureBuilder(BaseEstimator, TransformerMixin):
    """Derive features and winsorise raw numerics at train-fitted quantiles."""

    def __init__(self, lower_q: float = 0.0001, upper_q: float = 0.9999):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        raw = derive_basic_features(X)            # unclipped, TRAIN rows only
        self.bounds_ = {
            c: (float(raw[c].quantile(self.lower_q)), float(raw[c].quantile(self.upper_q)))
            for c in C.RAW_NUMERIC
        }
        return self

    def transform(self, X):
        return derive_basic_features(X, self.bounds_)

    def transform_with_flags(self, X):
        return derive_basic_features(X, self.bounds_, return_oor=True)
