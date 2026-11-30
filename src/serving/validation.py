"""Dependency-free, vectorised payload validation (second line of defence behind Pydantic).

Policy
  * missing OPTIONAL fields (v1..v28) / NaN  -> accepted, median-imputed downstream
  * impossible values (negative amount, non-numeric, non-finite, beyond hard bounds, missing id/time/amount) -> REJECTED
  * plausible extremes (e.g. amount = 500 000, |v| = 400) -> accepted and winsorised at train-fitted quantiles
"""
import numpy as np
import pandas as pd

from .. import config as C


def validate_frame(df: pd.DataFrame) -> pd.Series:
    """Return a Series of error strings aligned to df.index ('' means valid)."""
    err = pd.Series("", index=df.index, dtype=object)

    def mark(mask, msg):
        mask = pd.Series(np.asarray(mask), index=df.index) & (err == "")
        err.loc[mask] = msg

    for col in C.REQUIRED_FIELDS:
        if col not in df.columns:
            mark(np.ones(len(df), bool), f"missing required field '{col}'")
    if len(df) == 0:
        return err

    if C.ID_COL in df.columns:
        ids = df[C.ID_COL]
        sid = ids.astype(str)
        mark(ids.isna() | sid.str.strip().eq("") | (sid.str.len() > C.MAX_STR_LEN),
             "transaction_id must be a non-empty string (<=64 chars)")

    cols = [c for c in C.FIELD_BOUNDS if c in df.columns]
    try:                                              # fast path: vectorised over all numeric fields at once
        arr = df[cols].astype(float).to_numpy()
    except (ValueError, TypeError):
        arr = None
    if arr is not None:
        lo = np.array([C.FIELD_BOUNDS[c][0] for c in cols])
        hi = np.array([C.FIELD_BOUNDS[c][1] for c in cols])
        absent, inf = np.isnan(arr), np.isinf(arr)
        outside = ~absent & ~inf & ((arr < lo) | (arr > hi))
        for j, col in enumerate(cols):
            if inf[:, j].any():
                mark(inf[:, j], f"{col} must be finite")
            if outside[:, j].any():
                mark(outside[:, j], f"{col} must be within [{lo[j]:g}, {hi[j]:g}]")
            if col in C.REQUIRED_FIELDS and absent[:, j].any():
                mark(absent[:, j], f"{col} is required")
        return err

    for col, (lo, hi) in C.FIELD_BOUNDS.items():      # slow path: some value is not convertible -> find which
        if col not in df.columns:
            continue
        raw = df[col]
        num = pd.to_numeric(raw, errors="coerce")
        present = raw.notna() & ~raw.astype(str).str.strip().eq("")
        mark(present & num.isna(), f"{col} must be numeric")
        mark(present & num.notna() & ~np.isfinite(num.astype(float)), f"{col} must be finite")
        mark(present & num.notna() & ((num < lo) | (num > hi)), f"{col} must be within [{lo:g}, {hi:g}]")
        if col in C.REQUIRED_FIELDS:
            mark(~present, f"{col} is required")
    return err
