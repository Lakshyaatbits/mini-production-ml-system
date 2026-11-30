"""Metric helpers shared by training, evaluation and benchmarks."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from . import config as C


def cost_curve(y, score, amount, review_cost: float = C.REVIEW_COST):
    """Total cost when flagging the top-k scores, for every k (vectorised).

    cost(k) = fraud amount NOT in the top-k  +  review_cost * k
    """
    order = np.argsort(-score, kind="stable")
    y_s, a_s, s_s = np.asarray(y)[order], np.asarray(amount)[order], np.asarray(score)[order]
    caught = np.cumsum(a_s * y_s)
    total_fraud = float((np.asarray(amount) * np.asarray(y)).sum())
    k = np.arange(1, len(y_s) + 1)
    cost = (total_fraud - caught) + review_cost * k
    return k, cost, s_s, total_fraud


def choose_threshold(y, score, amount, review_cost: float = C.REVIEW_COST) -> dict:
    """Cost-optimal threshold: minimise missed-fraud amount + review cost on validation."""
    k, cost, s_sorted, total_fraud = cost_curve(y, score, amount, review_cost)
    i = int(np.argmin(cost))
    if cost[i] >= total_fraud:                 # flagging nothing is cheaper
        return dict(threshold=float(s_sorted[0]) + 1e-9, cost=float(total_fraud), no_model_cost=float(total_fraud), k=0)
    thr = float(s_sorted[i])                   # flag score >= thr  (includes ties)
    return dict(threshold=thr, cost=float(cost[i]), no_model_cost=float(total_fraud), k=i + 1)


def recall_at_precision(y, score, min_precision: float) -> float:
    p, r, _ = precision_recall_curve(y, score)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def evaluate_scores(y, score, amount, threshold: float, review_cost: float = C.REVIEW_COST) -> dict:
    y = np.asarray(y)
    flag = np.asarray(score) >= threshold
    amount = np.asarray(amount)
    missed = float(amount[(y == 1) & ~flag].sum())
    cost = missed + review_cost * float(flag.sum())
    no_model = float(amount[y == 1].sum())
    tp = int(((y == 1) & flag).sum())
    fp = int(((y == 0) & flag).sum())
    fn = int(((y == 1) & ~flag).sum())
    tn = int(((y == 0) & ~flag).sum())
    return dict(
        pr_auc=float(average_precision_score(y, score)),
        roc_auc=float(roc_auc_score(y, score)),
        f1_macro=float(f1_score(y, flag, average="macro")),
        precision=float(precision_score(y, flag, zero_division=0)),
        recall=float(recall_score(y, flag, zero_division=0)),
        recall_at_p50=recall_at_precision(y, score, 0.5),
        recall_at_p20=recall_at_precision(y, score, 0.2),
        flag_rate_pct=100 * float(flag.mean()),
        cost=cost, no_model_cost=no_model,
        cost_saving_pct=100 * (1 - cost / no_model) if no_model > 0 else float("nan"),
        confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn),
        threshold=float(threshold),
    )
