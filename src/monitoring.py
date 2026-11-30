"""Drift monitoring: PSI + KS per feature, score drift, out-of-range inputs, retrain policy.

Library functions are used by `train.py` (reference snapshot), by the weekly monitoring
job (`python -m src.monitoring`) and by unit tests.
"""
import argparse
import logging

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import config as C
from .data_pipeline import dump_json

log = logging.getLogger("monitoring")
EPS = 1e-4
CYCLIC = ["hour_of_day"]      # periodic by construction: PSI over windows shorter than 24 h is not meaningful


# ----------------------------------------------------------------------------- PSI
def psi_from_props(expected, actual, eps: float = EPS) -> float:
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_bin_edges(x: pd.Series, n_bins: int = 10) -> list:
    x = x.dropna()
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return [float(e) for e in edges]


def numeric_props(x: pd.Series, edges: list) -> np.ndarray:
    """Bin proportions + a dedicated 'missing' bin as the last element."""
    x = pd.to_numeric(x, errors="coerce")
    miss = x.isna().mean()
    idx = np.searchsorted(edges, x.dropna().to_numpy(), side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1) / max(len(x), 1)
    return np.append(counts, miss)


# ----------------------------------------------------------------------------- reference
def build_reference(feat_train: pd.DataFrame, scores_train: np.ndarray, bounds: dict | None = None,
                    sample_n: int = 10_000, seed: int = C.SEED) -> dict:
    ref = {"numeric": {}, "bounds": bounds or {}}
    for c in C.NUMERIC:
        edges = numeric_bin_edges(feat_train[c])
        ref["numeric"][c] = dict(edges=edges, props=numeric_props(feat_train[c], edges).tolist())
    s_edges = [float(e) for e in np.unique(np.quantile(scores_train, np.linspace(0, 1, 11)[1:-1]))]
    ref["score"] = dict(edges=s_edges, props=numeric_props(pd.Series(scores_train), s_edges).tolist())
    ref["sample"] = feat_train[C.NUMERIC].sample(min(sample_n, len(feat_train)), random_state=seed).reset_index(drop=True)
    return ref


# ----------------------------------------------------------------------------- reports
def status_for(psi: float, ks: float | None = None) -> str:
    if psi >= C.PSI_ALERT or (ks is not None and ks >= C.KS_ALERT and psi >= C.PSI_WARN):
        return "ALERT"
    if psi >= C.PSI_WARN:
        return "WARN"
    return "OK"


def drift_report(feat_cur: pd.DataFrame, scores_cur: np.ndarray, ref: dict) -> dict:
    """Compare one window of (features, scores) against the training reference."""
    rep = {"n": int(len(feat_cur)), "features": {}, "alerts": []}
    for c in C.NUMERIC:
        r = ref["numeric"][c]
        psi = psi_from_props(r["props"], numeric_props(feat_cur[c], r["edges"]))
        cur = feat_cur[c].dropna()
        d = float(ks_2samp(ref["sample"][c].dropna(), cur).statistic) if len(cur) else float("nan")
        rep["features"][c] = dict(psi=round(psi, 4), ks=round(d, 4), status="N/A" if c in CYCLIC else status_for(psi, d))
    oor = np.zeros(len(feat_cur), dtype=bool)
    for c, (lo, hi) in ref.get("bounds", {}).items():
        x = feat_cur[c]
        oor |= ((x < lo) | (x > hi)).to_numpy()
    rep["out_of_range_rate"] = round(float(oor.mean()), 5) if len(oor) else 0.0
    s_psi = psi_from_props(ref["score"]["props"], numeric_props(pd.Series(scores_cur), ref["score"]["edges"]))
    rep["score_psi"] = round(s_psi, 4)
    rep["score_status"] = status_for(s_psi)
    for name, v in rep["features"].items():
        if v["status"] == "ALERT":
            rep["alerts"].append(f"feature drift: {name} PSI={v['psi']}")
    if s_psi >= C.PSI_ALERT:
        rep["alerts"].append(f"score drift: PSI={rep['score_psi']}")
    if rep["out_of_range_rate"] >= C.OOR_ALERT:
        rep["alerts"].append(f"input range: {100 * rep['out_of_range_rate']:.2f}% of rows beyond train bounds")
    return rep


def should_retrain(history: list, top_features: list, recall_drop: float | None = None) -> dict:
    """Retraining policy evaluated over consecutive weekly reports (oldest -> newest).

    Triggers (any one):
      R1  >=2 of the top-5 important features at PSI >= 0.25 in the latest window
      R2  score PSI >= 0.25 in two consecutive windows
      R3  out-of-range input rate >= 2 % in the latest window (values beyond train winsorisation bounds)
      R4  recall at the production threshold fell by >= 15 % (relative) on labelled data
    """
    reasons = []
    last = history[-1]
    top = [f for f in top_features[:5] if f in last["features"]]
    n_bad = sum(last["features"][f]["psi"] >= C.PSI_ALERT for f in top)
    if n_bad >= 2:
        reasons.append(f"R1: {n_bad} of top-5 features have PSI >= {C.PSI_ALERT}")
    if len(history) >= 2 and all(h["score_psi"] >= C.PSI_ALERT for h in history[-2:]):
        reasons.append("R2: score PSI above alert level in 2 consecutive windows")
    if last.get("out_of_range_rate", 0.0) >= C.OOR_ALERT:
        reasons.append("R3: out-of-range input rate >= 2%")
    if recall_drop is not None and recall_drop >= 0.15:
        reasons.append(f"R4: recall dropped {100 * recall_drop:.0f}% vs validation")
    return dict(retrain=bool(reasons), reasons=reasons)


def system_alerts(p95_ms: float, error_rate: float, fallback_rate: float) -> list:
    out = []
    if p95_ms > C.LATENCY_P95_BUDGET_MS:
        out.append(f"latency: p95 {p95_ms:.1f} ms > {C.LATENCY_P95_BUDGET_MS} ms budget")
    if error_rate > C.ERROR_RATE_ALERT:
        out.append(f"error rate {100 * error_rate:.2f}% > {100 * C.ERROR_RATE_ALERT:.0f}%")
    if fallback_rate > C.FALLBACK_RATE_ALERT:
        out.append(f"fallback rate {100 * fallback_rate:.2f}% > {100 * C.FALLBACK_RATE_ALERT:.1f}%")
    return out


# ----------------------------------------------------------------------------- weekly job
def run_weekly(artifact_dir=C.ARTIFACT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .data_pipeline import load_raw, temporal_split
    from .serving.service import ScoringService

    svc = ScoringService(artifact_dir)
    ref = joblib.load(artifact_dir / "reference.joblib")
    meta = svc.metadata
    from .features import derive_basic_features
    df = load_raw()
    _, val, test = temporal_split(df)
    top = [f for f, _ in sorted(meta.get("permutation_importance", {}).items(), key=lambda kv: -kv[1])]

    def window(d):
        feats = derive_basic_features(d)            # raw (unclipped) features
        scores = svc.predict_frame(d)["fraud_score"].to_numpy()
        return feats, scores

    windows = [("validation (reference check)", val)]
    edges = np.linspace(test[C.TIME_COL].min(), test[C.TIME_COL].max() + 1, 4)
    for k in range(3):
        m = (test[C.TIME_COL] >= edges[k]) & (test[C.TIME_COL] < edges[k + 1])
        windows.append((f"test window {k + 1}", test[m]))
    reports, history = {}, []
    for name, d in windows:
        f, s = window(d)
        reports[name] = drift_report(f, s, ref)
        if name.startswith("test"):
            history.append(reports[name])
    decision = should_retrain(history, top)
    # rolling reference: compare each test window with the most recent labelled window (validation)
    fv, sv = window(val)
    ref_val = build_reference(fv, sv, bounds=ref.get("bounds"))
    rolling = {n: drift_report(*window(d), ref_val) for n, d in windows if n.startswith("test")}
    out = dict(windows=reports, rolling_windows=rolling, top_features=top[:8], retrain_decision=decision,
               thresholds=dict(psi_warn=C.PSI_WARN, psi_alert=C.PSI_ALERT, ks_alert=C.KS_ALERT,
                               out_of_range_alert=C.OOR_ALERT))
    dump_json(out, artifact_dir / "drift_report.json")

    # heat-map figure
    names = list(reports)
    feats = [f for f in C.NUMERIC if f not in CYCLIC]
    mat = np.array([[reports[n]["features"][f]["psi"] for n in names] for f in feats])
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    im = ax.imshow(np.clip(mat, 0, 1.0), cmap="YlOrRd", aspect="auto", vmin=0, vmax=0.5)
    ax.set_xticks(range(len(names)), [n.replace(" (reference check)", "\n(ref. check)") for n in names], fontsize=8)
    ax.set_yticks(range(len(feats)), feats, fontsize=6.5)
    for i in range(len(feats)):
        for j in range(len(names)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if mat[i, j] > 0.3 else "black")
    ax.set_title("Feature PSI vs. training reference (WARN ≥ 0.10, ALERT ≥ 0.25)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.035)
    fig.tight_layout()
    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURE_DIR / "drift_psi_heatmap.png", dpi=200)
    plt.close(fig)
    for n, r in reports.items():
        log.info("%-30s score_psi=%.3f alerts=%d", n, r["score_psi"], len(r["alerts"]))
    for n, r in rolling.items():
        log.info("rolling vs validation  %-18s score_psi=%.3f alerts=%d", n, r["score_psi"], len(r["alerts"]))
    log.info("top features: %s", top[:5])
    log.info("retrain decision: %s", decision)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    argparse.ArgumentParser(description="Weekly drift-monitoring job").parse_args()
    run_weekly()
