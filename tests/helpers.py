import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.data_pipeline import temporal_split
from src.train import train_pipeline


def fake_creditcard(n=30_000, seed=7) -> pd.DataFrame:
    """Small synthetic frame with the same schema as the Kaggle data (for fast, offline unit tests only)."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 172_800, n))
    fraud = (rng.random(n) < 0.01).astype(int)
    V = rng.normal(size=(n, 28))
    V[:, 13] -= 4.0 * fraud            # v14 low for fraud
    V[:, 3] += 3.0 * fraud             # v4 high for fraud
    df = pd.DataFrame(V, columns=C.V_COLS)
    df.insert(0, C.TIME_COL, t)
    df["amount"] = np.round(rng.lognormal(3, 1.2, n), 2)
    df[C.TARGET] = fraud
    df.insert(0, C.ID_COL, [f"TXN{i:07d}" for i in range(n)])
    return df


@lru_cache(maxsize=1)
def tiny_world():
    df = fake_creditcard()
    train, val, test = temporal_split(df)
    art = Path(tempfile.mkdtemp())
    meta = train_pipeline(train, val, grid=dict(lr=[0.1], leaves=[8], pos_weight=[10]), max_iter=30,
                          artifact_dir=art, verbose=False)
    return dict(df=df, train=train, val=val, test=test, art=art, meta=meta)
