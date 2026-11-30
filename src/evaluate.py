"""Held-out evaluation on the temporal TEST window (scored once) + figures.

Outputs: artifacts/metrics.json and reports/figures/*.png
Usage:   python -m src.evaluate
"""
import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from . import config as C
from . import data_pipeline as D
from .baseline import rule_score
from .metrics import choose_threshold, cost_curve, evaluate_scores
from .plotting import PALETTE, plt, save, style

log = logging.getLogger("evaluate")


def bootstrap_ci(y, s, n=200, seed=C.SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        vals.append(average_precision_score(y[i], s[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    style()
    A = C.ARTIFACT_DIR
    meta = json.loads((A / "metadata.json").read_text())
    prep, model = joblib.load(A / "preprocessor.joblib"), joblib.load(A / "model.joblib")
    lin = joblib.load(A / "baseline_logreg.joblib")
    cap = meta["cost_amount_cap"]
    rules, flag_at = [tuple(r) for r in meta["rules"]], meta["rule_flag_at"]

    df = D.load_raw()
    train, val, test = D.temporal_split(df)
    y_va, y_te = val[C.TARGET].to_numpy(), test[C.TARGET].to_numpy()
    amt_va, amt_te = np.minimum(val["amount"].to_numpy(), cap), np.minimum(test["amount"].to_numpy(), cap)

    s_te = model.predict_proba(prep.transform(test))[:, 1]
    s_va = model.predict_proba(prep.transform(val))[:, 1]
    l_te = lin["model"].predict_proba(lin["preprocessor"].transform(test))[:, 1]
    l_va = lin["model"].predict_proba(lin["preprocessor"].transform(val))[:, 1]
    thr_hgb = meta["threshold"]
    thr_lr = choose_threshold(y_va, l_va, amt_va)["threshold"]
    rule_te = rule_score(test, rules)
    thr_rule = flag_at / len(rules) - 1e-9

    models = {
        "No model (flag nothing)": None,
        f"Rule scorecard (>={flag_at} of {len(rules)} signals)": (rule_te, thr_rule),
        "Logistic regression (balanced)": (l_te, thr_lr),
        "HistGradientBoosting (production)": (s_te, thr_hgb),
    }
    results = {}
    for name, v in models.items():
        if v is None:
            no_model = float(amt_te[y_te == 1].sum())
            results[name] = dict(cost=no_model, no_model_cost=no_model, cost_saving_pct=0.0, recall=0.0, precision=float("nan"),
                                 flag_rate_pct=0.0, pr_auc=float(y_te.mean()), roc_auc=0.5, f1_macro=float("nan"))
            continue
        score, thr = v
        results[name] = evaluate_scores(y_te, score, amt_te, thr)
    results["HistGradientBoosting (production)"]["pr_auc_ci95"] = bootstrap_ci(y_te, s_te)
    results["Logistic regression (balanced)"]["pr_auc_ci95"] = bootstrap_ci(y_te, l_te)
    for k, r in results.items():
        log.info("%-38s PR-AUC %.3f  recall %.3f  prec %.3f  cost-saving %.1f%%", k, r["pr_auc"], r["recall"],
                 r.get("precision", float("nan")), r["cost_saving_pct"])

    # ---- weekly performance on test (drift begins mid-way) -------------------------------------
    edges = np.linspace(test[C.TIME_COL].min(), test[C.TIME_COL].max() + 1, 4)
    wk = np.digitize(test[C.TIME_COL].to_numpy(), edges[1:-1])
    weekly = []
    for k in range(3):
        m = wk == k
        ev = evaluate_scores(y_te[m], s_te[m], amt_te[m], thr_hgb)
        weekly.append(dict(week=k + 1, rows=int(m.sum()), frauds=int(y_te[m].sum()), fraud_rate_pct=round(100 * y_te[m].mean(), 3),
                           pr_auc=ev["pr_auc"], recall=ev["recall"], precision=ev["precision"],
                           flag_rate_pct=ev["flag_rate_pct"], cost_saving_pct=ev["cost_saving_pct"]))
    # ---- feature importance (from training-time validation sample) ------------------------------
    imp = sorted(meta["permutation_importance"].items(), key=lambda kv: -kv[1])

    out = dict(models=results, weekly=weekly, top_features=imp,
               test_rows=int(len(test)), test_frauds=int(y_te.sum()), cost_amount_cap=cap,
               review_cost=C.REVIEW_COST)
    D.dump_json(out, A / "metrics.json")

    # ============================== figures ==============================
    # 1) PR curves
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    for name, sc, col in [("HistGradientBoosting", s_te, PALETTE["model"]), ("Logistic regression", l_te, PALETTE["logreg"])]:
        p, r, _ = precision_recall_curve(y_te, sc)
        ax.plot(r, p, color=col, lw=1.6, label=f"{name} (AP {average_precision_score(y_te, sc):.2f})")
    p, r, _ = precision_recall_curve(y_te, rule_te)
    ax.plot(r, p, color=PALETTE["rule"], lw=1.2, label=f"Rule scorecard (AP {average_precision_score(y_te, rule_te):.2f})")
    rr = results["HistGradientBoosting (production)"]
    ax.scatter([rr["recall"]], [rr["precision"]], color=PALETTE["accent"], zorder=5, s=22, label="Chosen operating point")
    ax.axhline(y_te.mean(), color="k", ls=":", lw=0.8)
    ax.text(0.98, y_te.mean() + 0.02, "random = fraud rate", ha="right", fontsize=6)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision–recall (test)")
    ax.legend(loc="lower left", frameon=False); ax.set_ylim(0, 1.02)
    save(fig, "pr_curves.png")

    # 2) cost vs. flagged volume on validation, with chosen threshold
    k, cost, _, total = cost_curve(y_va, s_va, amt_va)
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    pct = 100 * k / len(k)
    ax.plot(pct, cost / 1e3, color=PALETTE["model"], lw=1.6)
    ax.axhline(total / 1e3, color=PALETTE["rule"], ls="--", lw=1)
    ax.text(4.9, total / 1e3 * 1.05, "no model (flag nothing)", ha="right", fontsize=6)
    ik = int(np.argmin(cost))
    ax.scatter([pct[ik]], [cost[ik] / 1e3], color=PALETTE["accent"], zorder=5, s=22)
    ax.annotate(f"optimum: flag {pct[ik]:.2f}%", (pct[ik], cost[ik] / 1e3), xytext=(pct[ik] + 0.8, total / 1e3 * 0.5), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.set_xlim(0, 5); ax.set_ylim(0, total / 1e3 * 1.6); ax.set_xlabel("% of transactions flagged for review"); ax.set_ylabel("Expected cost (EUR thousand)")
    ax.set_title("Cost-optimal threshold (validation)")
    save(fig, "cost_curve.png")

    # 3) feature importance
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    top = imp[:10][::-1]
    ax.barh([t[0] for t in top], [t[1] for t in top], color=PALETTE["model"])
    ax.set_xlabel("Δ PR-AUC when permuted (validation)"); ax.set_title("Permutation importance (top 10)")
    save(fig, "feature_importance.png")

    # 4) performance across the three consecutive test sub-windows
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    w = [f"W{r['week']}\n({r['frauds']} fraud)" for r in weekly]
    ax.plot(w, [r["recall"] for r in weekly], marker="o", color=PALETTE["model"], label="Recall @ threshold")
    ax.plot(w, [r["precision"] for r in weekly], marker="s", color=PALETTE["logreg"], label="Precision @ threshold")
    ax.plot(w, [r["pr_auc"] for r in weekly], marker="^", color=PALETTE["ok"], label="PR-AUC")
    ax.set_ylim(0, 1.05); ax.set_title("Test sub-windows (~2.8 h each)"); ax.legend(frameon=False, loc="lower left")
    save(fig, "weekly_performance.png")

    # 5) split timeline: fraud rate per 2-hour bin with the cut-offs
    t1, t2 = D.temporal_cutoffs(df)
    hrs = df[C.TIME_COL] / 3600
    bins = np.arange(0, 50, 2)
    d2 = df.assign(bin=np.digitize(hrs, bins) - 1)
    g = d2.groupby("bin")[C.TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(6.8, 2.0))
    ax.bar(bins[g.index] + 1, g.values, width=1.8, color=PALETTE["rule"])
    for lo, hi, lab, col in [(0, t1 / 3600, "TRAIN", PALETTE["model"]), (t1 / 3600, t2 / 3600, "VALIDATION", PALETTE["logreg"]),
                             (t2 / 3600, hrs.max(), "TEST", PALETTE["accent"])]:
        ax.axvspan(lo, hi, color=col, alpha=0.12)
        ax.text((lo + hi) / 2, g.max() * 1.02, lab, ha="center", fontsize=7, color=col, fontweight="bold")
    ax.set_xlabel("Hours since first transaction"); ax.set_ylabel("Fraud rate (%)"); ax.set_ylim(0, g.max() * 1.18)
    ax.set_title("Strict temporal split: every validation/test transaction is later than all training transactions")
    save(fig, "split_timeline.png")
    log.info("metrics + figures written")


if __name__ == "__main__":
    main()
