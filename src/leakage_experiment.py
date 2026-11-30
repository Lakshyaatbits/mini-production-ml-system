"""Quantifies WHY the leakage safeguards matter (controlled experiments, same model & settings).

  A  proper temporal split (train < val)                     - what we ship
  B  random stratified split of the same pool                - rows from the future sit in train
  C  temporal split + raw `time_seconds` counter as feature   - looks harmless, cannot generalise forward
"""
import json
import logging

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from . import config as C
from . import data_pipeline as D
from .train import make_hgb, make_preprocessor

log = logging.getLogger("leakage")


def _fit_eval(tr, te, hp, extra=None):
    prep = make_preprocessor("tree").fit(tr)
    Xtr, Xte = prep.transform(tr), prep.transform(te)
    if extra:
        Xtr, Xte = np.column_stack([Xtr, tr[extra].to_numpy(float)]), np.column_stack([Xte, te[extra].to_numpy(float)])
    m = make_hgb(hp["lr"], hp["leaves"], hp["pos_weight"], hp["max_iter"])
    m.fit(Xtr, tr[C.TARGET])
    return float(average_precision_score(te[C.TARGET], m.predict_proba(Xte)[:, 1]))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hp = json.loads((C.ARTIFACT_DIR / "metadata.json").read_text())["hyperparameters"]
    df = D.load_raw()
    train, val, test = D.temporal_split(df)
    pool = df[df[C.TIME_COL] < D.temporal_cutoffs(df)[1]]             # train+val pool
    rows = {}
    rows["A_temporal_split"] = _fit_eval(train, val, hp)
    rs = []
    for seed in range(5):                                               # random split is high-variance: average 5 seeds
        a, b = train_test_split(pool, test_size=len(val), stratify=pool[C.TARGET], random_state=C.SEED + seed)
        rs.append(_fit_eval(a, b, hp))
    rows["B_random_split_mean"], rows["B_random_split_std"] = float(np.mean(rs)), float(np.std(rs))
    rows["C_temporal_plus_time_counter"] = _fit_eval(train, val, hp, extra=[C.TIME_COL])
    rows["note"] = "Same hyper-parameters; A and C evaluated on the validation window, B on equally sized random hold-outs (5 seeds)."
    D.dump_json(rows, C.ARTIFACT_DIR / "leakage_experiment.json")
    log.info(rows)


if __name__ == "__main__":
    main()
