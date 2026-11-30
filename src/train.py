"""Model fitting, tuning and artifact export.

Leakage discipline
  * every fitted object (winsorisation bounds, imputer, scaler, rule cut-offs, model) sees TRAIN rows only
  * hyper-parameters and the decision threshold are selected on the temporal VALIDATION window
  * the TEST window is untouched here (scored once in evaluate.py)

Usage: python -m src.train [--quick]
"""
import argparse
import itertools
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import data_pipeline as D
from .baseline import fit_rules, rule_points
from .features import TransactionFeatureBuilder
from .metrics import choose_threshold, evaluate_scores
from .monitoring import build_reference

log = logging.getLogger("train")


# ----------------------------------------------------------------------------- preprocessing
def make_preprocessor(kind: str = "tree") -> Pipeline:
    """feature builder -> column transformer.  kind: 'tree' (impute) or 'linear' (impute + standardise)."""
    num = SimpleImputer(strategy="median") if kind == "tree" else Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    ct = ColumnTransformer([("num", num, C.NUMERIC)], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("features", TransactionFeatureBuilder()), ("columns", ct)])


def make_hgb(lr, leaves, pos_weight, max_iter, l2=1.0, min_leaf=40) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=lr, max_leaf_nodes=leaves, max_iter=max_iter, min_samples_leaf=min_leaf,
        l2_regularization=l2,
        class_weight={0: 1.0, 1: float(pos_weight)},       # cost-sensitive loss (no oversampling)
        early_stopping=False, random_state=C.SEED,
    )


# ----------------------------------------------------------------------------- training
def train_pipeline(train, val, grid=None, max_iter=150, artifact_dir=C.ARTIFACT_DIR, verbose=True) -> dict:
    t_start = time.time()
    grid = grid or dict(lr=[0.05, 0.1], leaves=[8, 16], pos_weight=[1, 10, 50])
    y_tr, y_va = train[C.TARGET].to_numpy(), val[C.TARGET].to_numpy()

    # ---- production preprocessor (fit on TRAIN only) ----------------------------------------
    prep = make_preprocessor("tree").fit(train)
    X_tr, X_va = prep.transform(train), prep.transform(val)
    cap = float(np.quantile(train["amount"], 0.999))           # cost amounts capped at train p99.9
    amt_va = np.minimum(val["amount"].to_numpy(), cap)

    # ---- baselines ---------------------------------------------------------------------------
    rules = fit_rules(train)
    base = {}
    for k in (1, 2, 3):                                     # rule baseline: choose flag_at on validation cost
        flag = rule_points(val, rules).to_numpy() >= k
        base[f"rule_flag_at_{k}_val_cost"] = float(amt_va[(y_va == 1) & ~flag].sum() + C.REVIEW_COST * flag.sum())
    flag_at = int(min((1, 2, 3), key=lambda k: base[f"rule_flag_at_{k}_val_cost"]))
    lin_prep = make_preprocessor("linear").fit(train)
    logreg = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.1)
    logreg.fit(lin_prep.transform(train), y_tr)
    lr_val = logreg.predict_proba(lin_prep.transform(val))[:, 1]
    lr_thr = choose_threshold(y_va, lr_val, amt_va)
    base["logreg_val_pr_auc"] = float(average_precision_score(y_va, lr_val))
    if verbose:
        log.info("rules %s flag_at=%d | logreg val PR-AUC %.4f", rules, flag_at, base["logreg_val_pr_auc"])

    # ---- hyper-parameter search on validation PR-AUC ---------------------------------------
    results, best = [], None
    for lr_, leaves, pw in itertools.product(grid["lr"], grid["leaves"], grid["pos_weight"]):
        t0 = time.time()
        m = make_hgb(lr_, leaves, pw, max_iter).fit(X_tr, y_tr)
        ap = float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))
        results.append(dict(lr=lr_, leaves=leaves, pos_weight=pw, val_pr_auc=round(ap, 4), fit_s=round(time.time() - t0, 1)))
        if verbose:
            log.info("grid %s", results[-1])
        if best is None or ap > best[0]:
            best = (ap, m, dict(lr=lr_, leaves=leaves, pos_weight=pw, max_iter=max_iter))
    ap_best, model, hp = best

    # ---- cost-optimal decision threshold on validation ------------------------------------
    va_scores = model.predict_proba(X_va)[:, 1]
    thr = choose_threshold(y_va, va_scores, amt_va)
    val_metrics = evaluate_scores(y_va, va_scores, amt_va, thr["threshold"])

    # ---- permutation importance on validation (used by the monitoring policy) ------------------
    pi = permutation_importance(model, X_va, y_va, scoring="average_precision",
                                n_repeats=3, random_state=C.SEED, n_jobs=1)
    importance = {n: round(float(v), 5) for n, v in zip(C.NUMERIC, pi.importances_mean)}

    # ---- reference snapshot for drift monitoring (TRAIN only, unclipped features) --------------
    from .features import derive_basic_features
    feat_tr = derive_basic_features(train)
    ref = build_reference(feat_tr, model.predict_proba(X_tr)[:, 1], bounds=prep.named_steps["features"].bounds_)

    metadata = dict(
        model_version=C.MODEL_VERSION,
        trained_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        threshold=thr["threshold"], threshold_selection="min expected cost on validation",
        review_cost=C.REVIEW_COST, cost_amount_cap=cap, rules=rules, rule_flag_at=flag_at,
        hyperparameters=hp, grid_results=results, best_val_pr_auc=round(ap_best, 4),
        baselines_val=base, logreg_threshold=lr_thr,
        validation_metrics=val_metrics,
        features=dict(numeric=C.NUMERIC),
        clip_bounds=prep.named_steps["features"].bounds_,
        permutation_importance=importance,
        train_rows=int(len(train)), train_fraud_rate=float(y_tr.mean()),
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                      pandas=pd.__version__, numpy=np.__version__),
        train_seconds=round(time.time() - t_start, 1),
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(prep, artifact_dir / "preprocessor.joblib", compress=3)
    joblib.dump(model, artifact_dir / "model.joblib", compress=3)
    joblib.dump(dict(preprocessor=lin_prep, model=logreg), artifact_dir / "baseline_logreg.joblib", compress=3)
    joblib.dump(ref, artifact_dir / "reference.joblib", compress=3)
    D.dump_json(metadata, artifact_dir / "metadata.json")
    return metadata


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="tiny grid for smoke tests")
    a = ap.parse_args()
    df = D.load_raw()
    train, val, test = D.temporal_split(df)
    D.dump_json(D.split_summary(train, val, test), C.ARTIFACT_DIR / "split_summary.json")
    audit = D.leakage_audit(df, train, val, test)
    audit["data_fingerprint_sha256_16"] = D.file_fingerprint()
    D.dump_json(audit, C.ARTIFACT_DIR / "leakage_audit.json")
    log.info("leakage audit: forbidden overlap=%s suspicious=%s fraud-row overlap=%s", audit["forbidden_overlap"],
             audit["suspicious_columns_dropped"], audit["duplicate_rows_across_partitions"]["fraud_rows"])
    grid = dict(lr=[0.1], leaves=[16], pos_weight=[10]) if a.quick else None
    meta = train_pipeline(train, val, grid=grid)
    log.info("done in %.0fs | threshold=%.4f | val PR-AUC=%.4f | val cost saving=%.1f%%",
             meta["train_seconds"], meta["threshold"], meta["best_val_pr_auc"],
             meta["validation_metrics"]["cost_saving_pct"])


if __name__ == "__main__":
    main()
