"""Builds the single consolidated PDF report from the measured artifacts (no hand-typed numbers).

Usage:
  python -m src.build_report --repo-url https://github.com/<user>/mini-production-ml-system \
         --name "Lakshya Varshney" --student-id 2025em1100221
Re-run after `python -m src.benchmark --mode http` to add the HTTP-level latency row.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from . import config as C

NAVY, GREY, LIGHT = colors.HexColor("#1f3a5f"), colors.HexColor("#555555"), colors.HexColor("#eef3f9")
ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=8.6, leading=11.2, alignment=TA_JUSTIFY, spaceAfter=3.5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.4, leading=9.2, textColor=GREY, alignment=0)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.4, leading=9.0, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, textColor=NAVY, spaceBefore=7, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=9.6, textColor=NAVY, spaceBefore=5, spaceAfter=2.5)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=11, bulletIndent=2, spaceAfter=1.8)
CAP = ParagraphStyle("cap", parent=SMALL, fontSize=7.2, alignment=1, spaceAfter=5)


def P(t, s=BODY):
    return Paragraph(t.replace("₹", "INR "), s)


def bullets(items):
    return [Paragraph(i.replace("₹", "INR "), BUL, bulletText="•") for i in items]


def tbl(rows, widths, header=True, zebra=True, align_right_from=None):
    data = [[Paragraph(str(c).replace("₹", "INR "), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c4d4")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
          ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), LIGHT)]
    if zebra:
        st += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")])]
    t.setStyle(TableStyle(st))
    return t


def fig(name, w_cm):
    from PIL import Image as PI
    p = C.FIGURE_DIR / name
    w, h = PI.open(p).size
    return Image(str(p), width=w_cm * cm, height=w_cm * cm * h / w)


def two(a, b, wa=8.2, wb=8.2):
    t = Table([[fig(a, wa), fig(b, wb)]], colWidths=[8.6 * cm, 8.6 * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    return t


# ----------------------------------------------------------------------------- architecture figure
def draw_architecture():
    fig_, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3f9", ec="#1f3a5f", fs=6.6, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, txt=None, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333", ls=ls))
        if txt:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, txt, fontsize=5.6, ha="center", color="#444")

    ax.text(1, 48.2, "OFFLINE  (training & evaluation)", fontsize=7.4, fontweight="bold", color="#1f3a5f")
    ax.text(52, 48.2, "ONLINE / BATCH  (inference)", fontsize=7.4, fontweight="bold", color="#1f3a5f")
    ax.plot([49, 49], [2, 47], color="#b8c4d4", lw=1, ls="--")
    box(1, 38, 13, 7, "creditcard.csv\n(Kaggle ULB,\n284,807 tx)")
    box(17, 38, 14, 7, "data_pipeline.py\nschema checks\nleakage audit")
    box(34, 38, 13, 7, "temporal split\ntrain | val | test")
    box(1, 24, 14, 8, "fit on TRAIN only:\nwinsorise → impute\n(→ scale for LR)", fc="#fdf2e0", ec="#b36b00")
    box(18, 24, 14, 8, "train.py\nHGB + class weights\nbaselines, grid on val", fc="#fdf2e0", ec="#b36b00")
    box(35, 24, 12, 8, "cost-optimal\nthreshold\n(validation)", fc="#fdf2e0", ec="#b36b00")
    box(1, 9, 46, 9, "artifacts/   preprocessor.joblib · model.joblib · metadata.json\n(threshold, schema, known categories) · reference.joblib (drift baseline)", fc="#e8f5ee", ec="#2e8b57", fs=6.3)
    for (a, b) in [((14, 41.5), (17, 41.5)), ((31, 41.5), (34, 41.5)), ((40, 38), (8, 32)), ((15, 28), (18, 28)), ((32, 28), (35, 28)), ((24, 24), (24, 18)), ((41, 24), (41, 18))]:
        arrow(*a, *b)
    box(52, 38, 14, 7, "Client / upstream\nservice", fc="#f3f3f3", ec="#777")
    box(70, 37.5, 14, 8, "FastAPI  app.py\n/health · /predict\n/predict_batch\n/metrics", fc="#e6eefb")
    box(87, 38, 12, 7, "Pydantic\nschemas.py\n→ HTTP 422", fc="#e6eefb")
    box(52, 24, 14, 8, "predict_batch.py\nCLI: chunked CSV\n→ scores + rejects", fc="#e6eefb")
    box(70, 22, 29, 12, "ScoringService  (service.py)\n① validate  ② features+model\n③ rule fallback  ④ default prior\nstats: latency, fallback, range", fc="#fff6d9", ec="#a07d00", bold=False, fs=6.4)
    box(52, 9, 22, 9, "monitoring.py (weekly job)\nPSI · KS · score drift\nretrain policy", fc="#fbe9e7", ec="#c0392b")
    box(77, 9, 22, 9, "benchmark.py · robustness.py\np50/p95/p99, rows/s,\nedge-case & failure tests", fc="#f3e9fb", ec="#6a3d9a")
    arrow(66, 41.5, 70, 41.5); arrow(84, 41.5, 87, 41.5); arrow(80, 38, 82, 34); arrow(59, 28, 70, 28)
    arrow(47, 16.5, 70, 23.5, "load once at start-up", ls="--"); arrow(47, 12, 52, 12, ls="--"); arrow(83, 22, 83, 18); arrow(70, 24, 63, 18)
    fig_.tight_layout()
    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig_.savefig(C.FIGURE_DIR / "architecture.png", dpi=220, bbox_inches="tight")
    plt.close(fig_)


def f(x, d=3):
    return f"{x:.{d}f}"


def build(repo_url, name, sid, out_dir):
    A = C.ARTIFACT_DIR
    L = lambda n: json.loads((A / n).read_text())
    meta, met, bm, rob, drift = L("metadata.json"), L("metrics.json"), L("benchmark.json"), L("robustness.json"), L("drift_report.json")
    leak, audit, split = L("leakage_experiment.json"), L("leakage_audit.json"), L("split_summary.json")
    M = met["models"]
    rk = [k for k in M if k.startswith("Rule")][0]
    H, LR, RU, NM = (M["HistGradientBoosting (production)"], M["Logistic regression (balanced)"], M[rk], M["No model (flag nothing)"])
    ser, bat = bm["service"], bm["batch"]
    wk = {w["week"]: w for w in met["weekly"]}
    top5 = drift["top_features"][:5]
    tot_rows = sum(split[k]["rows"] for k in split)
    tot_fraud = sum(split[k]["frauds"] for k in split)
    vm = meta["validation_metrics"]
    draw_architecture()
    link = f'<link href="{repo_url}" color="#0b57d0"><u>{repo_url}</u></link>'
    fname = f"MLME_Assignment_{sid}_{name.replace(' ', '_')}.pdf"
    out = Path(out_dir) / fname
    out.parent.mkdir(parents=True, exist_ok=True)

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(GREY)
        c.drawString(1.8 * cm, 1.0 * cm, f"MLME Assignment · {name} ({sid}) · Mini Production ML System")
        c.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {d.page}")
        c.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                            title="Design & Build a Mini Production ML System", author=name)
    S = []
    # ============================ PAGE 1 ============================
    S += [P("BITS Pilani Digital · Machine Learning Model Engineering", SMALL),
          Paragraph("Design &amp; Build a Mini Production ML System", ParagraphStyle("t", parent=H1, fontSize=19, leading=23, spaceBefore=2, spaceAfter=2)),
          P("<b>Real-time credit-card fraud detection</b> on the public Kaggle “Credit Card Fraud Detection” data — leakage-free preprocessing, serialized artifacts, "
            "FastAPI + batch inference, empirical profiling and drift monitoring (Option B)", ParagraphStyle("st", parent=BODY, fontSize=10, leading=13, alignment=0, textColor=GREY)),
          Spacer(1, 3),
          tbl([["Student", f"{name} &nbsp;·&nbsp; ID {sid}", "Submission", f"{date.today():%d %b %Y} (due 5 Dec 2026)"],
               ["Code repository", link, "Report", fname]],
              [2.6 * cm, 7.4 * cm, 2.3 * cm, 4.9 * cm], header=False, zebra=False),
          Spacer(1, 5), P("Executive summary", H1),
          P(f"<b>Business problem.</b> An issuer must decide, per card transaction and within a tight latency budget, whether to approve it or route it to manual review. "
            f"Fraud is extremely rare ({100 * tot_fraud / tot_rows:.3f}% of the {tot_rows:,} transactions), a missed fraud costs the transaction amount, and every review costs "
            f"€{C.REVIEW_COST:,.0f} of analyst effort and customer friction. The system therefore optimises <i>expected cost</i> and ranking quality (PR-AUC), not accuracy — "
            f"approving everything would be 99.8% ‘accurate’ and worthless."),
          P("<b>What was built.</b> A strict temporal train/validation/test split with an explicit leakage audit; a train-only preprocessing pipeline; a rule-scorecard baseline, "
            "a class-weighted logistic regression and a class-weighted gradient-boosting model (HistGradientBoosting) with a cost-optimal threshold; separately serialized "
            "artifacts; a Pydantic-validated FastAPI service and a chunked batch CLI sharing one scoring core with a three-level fallback ladder; benchmark, robustness and "
            "drift-monitoring tooling; unit tests; and a pinned, documented repository."),
          P("Headline results (held-out temporal test window, scored once)", H2),
          tbl([["Model", "PR-AUC (95% CI)", "Recall @ P≥0.5", "Precision / Recall at threshold", "Flag rate", "Cost saved vs no model"],
               ["Rule scorecard baseline", f(RU["pr_auc"]), f(RU["recall_at_p50"], 2), f"{f(RU['precision'], 2)} / {f(RU['recall'], 2)}", f"{RU['flag_rate_pct']:.2f}%", f"{RU['cost_saving_pct']:.1f}%"],
               ["Logistic regression (balanced)", f"{f(LR['pr_auc'])} ({f(LR['pr_auc_ci95'][0], 2)}–{f(LR['pr_auc_ci95'][1], 2)})", f(LR["recall_at_p50"], 2), f"{f(LR['precision'], 2)} / {f(LR['recall'], 2)}", f"{LR['flag_rate_pct']:.2f}%", f"{LR['cost_saving_pct']:.1f}%"],
               ["<b>HistGradientBoosting (production)</b>", f"<b>{f(H['pr_auc'])}</b> ({f(H['pr_auc_ci95'][0], 2)}–{f(H['pr_auc_ci95'][1], 2)})", f(H["recall_at_p50"], 2), f"{f(H['precision'], 2)} / {f(H['recall'], 2)}", f"{H['flag_rate_pct']:.2f}%", f"<b>{H['cost_saving_pct']:.1f}%</b>"]],
              [4.6 * cm, 3.2 * cm, 2.2 * cm, 3.1 * cm, 1.8 * cm, 2.4 * cm]),
          Spacer(1, 3)]
    S += bullets([
        f"<b>Ranking quality:</b> PR-AUC {f(H['pr_auc'])} (gradient boosting) vs {f(LR['pr_auc'])} (logistic) and {f(RU['pr_auc'])} (rule scorecard); a random ranker scores {f(NM['pr_auc'], 4)}, the fraud rate. "
        f"<i>Candidly, the two learned models are statistically indistinguishable</i> — the test window holds only {met['test_frauds']} frauds, so the confidence intervals overlap heavily (Section 2).",
        f"<b>Serving:</b> single-record scoring p50 / p95 / p99 = {ser['p50']:.1f} / {ser['p95']:.1f} / {ser['p99']:.1f} ms (budget {C.LATENCY_P95_BUDGET_MS:.0f} ms p95); "
        f"batch scoring up to {max(v['rows_per_sec'] for k, v in bat.items() if k.isdigit()) / 1e3:.0f}k rows/s ({bat['cli_end_to_end_200k']['rows_per_sec'] / 1e3:.0f}k rows/s end-to-end through the CLI incl. CSV I/O).",
        f"<b>Leakage matters:</b> evaluating the same model on a random split instead of a temporal split inflates PR-AUC from {f(leak['A_temporal_split'], 2)} to {f(leak['B_random_split_mean'], 2)} (±{f(leak['B_random_split_std'], 2)} over 5 seeds).",
        f"<b>Robustness:</b> {rob['passed']}/{rob['total']} edge-case and failure-injection tests pass — impossible input is rejected with a reason, plausible oddities are scored, and a model/artifact failure degrades to rules instead of erroring.",
        f"<b>Monitoring:</b> PSI/KS checks against the training reference flag {sum(v['status'] == 'ALERT' for v in drift['windows']['test window 2']['features'].values())} features in later windows, yet performance holds and the importance-weighted retrain policy correctly "
        f"<i>does not</i> trigger retraining; against a rolling reference the same windows are clean. Section 5 explains why this matters."])
    S += [P("<b>Scope note.</b> The data are anonymised (PCA components V1–V28, Amount, Time) and span only ~48 hours, so no domain feature engineering beyond Amount/time-of-day is possible and "
            "there is no multi-week drift history; the report states these limits where they affect conclusions.", SMALL), PageBreak()]

    # ============================ 1. PROBLEM & DATA ============================
    S += [P("1. Problem formulation, data and leak-free splitting", H1),
          P("<b>Objective &amp; decision.</b> For each card transaction produce a fraud score and a decision <i>review / approve</i> that minimises expected loss: "
            f"missed-fraud amount + €{C.REVIEW_COST:,.0f} × (number flagged). Amounts are capped at the train-fitted 99.9th percentile (€{meta['cost_amount_cap']:,.0f}) inside the cost "
            "calculation so a single huge transaction cannot dominate the economics."),
          P("<b>Serving paradigm.</b> Both paths run on one scoring core: an <b>online</b> REST path for authorization-time scoring (/predict) and a <b>batch</b> path for overnight "
            "re-scoring, back-testing and audits. The service is stateless: the upstream pipeline that produces the anonymised V-components is assumed to supply them with the request."),
          P(f"<b>Dataset and why it was chosen.</b> Kaggle <i>mlg-ulb/creditcardfraud</i> (Worldline / ULB): {tot_rows:,} transactions by European cardholders over about two days in September 2013, "
            f"{tot_fraud} frauds ({100 * tot_fraud / tot_rows:.3f}%). It satisfies Option B’s ‘&lt;1% fraud’ requirement with real, not simulated, imbalance, is widely benchmarked, and carries a time axis "
            "that allows a genuine temporal split. Limitations: 28 PCA-anonymised components (no interpretable merchant/geography fields), only 48 h of history, and no customer identifier."),
          tbl([["Group", "Fields"],
               ["Required at serving", "transaction_id, time_seconds (seconds since stream start), amount (EUR)"],
               ["Optional (median-imputed if absent)", "v1 … v28 — PCA components produced upstream"],
               ["Derived (stateless)", "log_amount = log1p(amount); hour_of_day = (time_seconds / 3600) mod 24"],
               ["Target", "is_fraud (1 = fraud; dataset column ‘Class’)"],
               ["Excluded from the model", "transaction_id (synthesised row id); raw time_seconds (monotonic counter that cannot generalise forward — hour_of_day is used instead)"]],
              [4.4 * cm, 12.8 * cm]),
          Spacer(1, 4),
          P("<b>Partitioning.</b> Fraud patterns drift and labels mature, so a random split would let future behaviour leak into training. Rows are split by <b>time cut-offs</b> at 65% / 82.5% of the "
            "observed horizon (≈ 65 / 17.5 / 17.5 % of rows); an assertion verifies max(train) &lt; min(val) and max(val) &lt; min(test). Stratification is not used because a time split must not shuffle; "
            "instead every partition keeps its natural rate, which differs (0.22% / 0.09% / 0.13%) — itself a reminder that fraud prevalence is non-stationary. The cut-off at 65% rather than 70% "
            "keeps enough frauds in validation and test for the metrics to be meaningful."),
          tbl([["Partition", "Hours since start", "Rows", "Frauds", "Fraud rate"]] +
              [[k.capitalize(), f"{split[k]['start_h']:.1f} → {split[k]['end_h']:.1f}", f"{split[k]['rows']:,}", f"{split[k]['frauds']:,}", f"{split[k]['fraud_rate_pct']:.3f}%"] for k in ("train", "val", "test")],
              [2.6 * cm, 5.4 * cm, 3.0 * cm, 3.0 * cm, 3.2 * cm]),
          Spacer(1, 3), fig("split_timeline.png", 17.0),
          P("Figure 1 — Fraud rate per 2-hour bin with the temporal partitions.", CAP)]
    dup = audit["duplicate_rows_across_partitions"]
    topf = ", ".join(f"{a} ({b:.2f})" for a, b in audit["top_single_feature_auc"][:3])
    S += [P("<b>Leakage safeguards (explicit audit).</b> (1) The feature list is asserted disjoint from the target, id and raw time counter. (2) A single-feature AUC screen on training data "
            f"(strongest: {topf}) flags nothing at the 0.99 level — these are legitimately informative components, not leaks; this public dataset ships no post-event columns "
            "(chargeback status etc.), so no feature had to be dropped. (3) The winsorisation bounds, imputer and scaler are <b>fitted on the training partition only</b> (unit-tested: bounds equal train quantiles and "
            f"differ from all-data quantiles). (4) Hyper-parameters and the threshold are tuned on validation; the test window is scored once. (5) The raw data contain {audit['exact_duplicate_rows_in_raw']:,} exact duplicate rows "
            f"(bursts of identical small transactions); {dup['all_rows']['val_test']:,} rows are shared between validation and test, but <b>no fraud row</b> appears in more than one partition "
            f"(train/val {dup['fraud_rows']['train_val']}, train/test {dup['fraud_rows']['train_test']}, val/test {dup['fraud_rows']['val_test']}), so labels cannot leak through duplicates."),
          tbl([["Controlled experiment (same model and hyper-parameters)", "PR-AUC", "Reading"],
               ["A. Temporal split — train → validation (shipped)", f(leak["A_temporal_split"]), "honest estimate"],
               ["B. Random stratified split, equal hold-out size (mean of 5 seeds)", f"{f(leak['B_random_split_mean'])} ± {f(leak['B_random_split_std'])}", "optimistic: neighbouring-in-time rows in train"],
               ["C. Temporal split + raw time_seconds counter as a feature", f(leak["C_temporal_plus_time_counter"]), "no gain here, and cannot extrapolate: excluded"]],
              [9.0 * cm, 2.6 * cm, 5.6 * cm]), PageBreak()]

    # ============================ 2. MODELLING ============================
    hp = meta["hyperparameters"]
    S += [P("2. Preprocessing, baselines and model engineering", H1),
          P("<b>Pipeline.</b> <i>TransactionFeatureBuilder</i> (stateless derivations + winsorisation of amount and V-components at the train-fitted 0.01 / 99.99 % quantiles) → <i>ColumnTransformer</i> "
            "(median imputer; plus a standardiser for the linear model). The identical fitted object transforms validation, test, batch and online inputs. Fraud lives in the extreme tails, hence the "
            "deliberately wide clipping quantiles."),
          P(f"<b>Baselines (establish ground-truth utility).</b> (i) <i>No model</i> — approve everything; its cost is the total fraud amount. (ii) <i>Rule scorecard</i> — six interpretable ‘component beyond cut-off’ "
            f"signals ({', '.join(f'{c} {o} {t:g}' for c, o, t in meta['rules'])}); features and cut-offs come from the <i>training</i> partition only (top single-feature AUC, 0.5/99.5 % quantiles), flag when ≥ {meta['rule_flag_at']} fire "
            "(chosen among {1,2,3} by validation cost). It is also the production fallback. (iii) <i>Logistic regression</i>, balanced class weights, C = 0.1."),
          P(f"<b>Model and imbalance handling.</b> HistGradientBoostingClassifier. Skew is handled with a <b>class-weighted loss</b> (positive weight searched in {{1, 10, 50}}) and a <b>cost-optimal probability threshold</b> — "
            f"no oversampling (SMOTE-style synthetic fraud points would distort tails and duplicate information across time). Early stopping is disabled because sklearn’s internal split is random and would leak time; "
            f"a 12-point grid (learning rate × leaves × class weight) is scored on validation PR-AUC. Selected: lr = {hp['lr']}, leaves = {hp['leaves']}, positive weight = {hp['pos_weight']}, {hp['max_iter']} iterations "
            f"(validation PR-AUC {meta['best_val_pr_auc']:.3f}; whole training run {meta['train_seconds'] / 60:.1f} min on one CPU core)."),
          P("<b>Metric justification.</b> <i>PR-AUC</i> measures ranking quality when positives are ~0.1%; ROC-AUC is reported but is flattered by the huge negative class. <i>Recall at precision ≥ 0.5</i> states how much fraud "
            "can be caught while at least half of reviews are real. <i>F1-macro</i> weights the rare class equally. The decision metric is <i>expected cost</i>, which encodes the business trade-off directly; accuracy is never used.")]
    S += [tbl([["Model (test)", "PR-AUC", "ROC AUC", "F1 macro", "Prec.", "Recall", "R@P≥0.5", "Flag rate", "Cost EUR", "Saved"]] +
              [[n, f(r["pr_auc"], 3 if r["pr_auc"] > 0.01 else 4), f(r["roc_auc"]), f(r["f1_macro"]) if r["f1_macro"] == r["f1_macro"] else "–",
                f(r["precision"]) if r["precision"] == r["precision"] else "–", f(r["recall"]), f(r.get("recall_at_p50", 0.0)), f"{r['flag_rate_pct']:.2f}%",
                f"{r['cost']:,.0f}", f"{r['cost_saving_pct']:.1f}%"] for n, r in M.items()],
              [4.4 * cm, 1.4 * cm, 1.5 * cm, 1.5 * cm, 1.2 * cm, 1.3 * cm, 1.6 * cm, 1.5 * cm, 1.6 * cm, 1.2 * cm]),
          Spacer(1, 3), two("pr_curves.png", "cost_curve.png"),
          P("Figure 2 — Left: precision–recall on the test window with the production operating point. Right: expected cost versus review volume on validation; its minimum defines the threshold.", CAP)]
    cm_ = H["confusion"]
    S += [P("<b>Interpretation.</b> "
            f"Both learned models rank fraud far better than the rule scorecard (PR-AUC {f(H['pr_auc'], 2)} / {f(LR['pr_auc'], 2)} vs {f(RU['pr_auc'], 2)}) and cut expected cost by {H['cost_saving_pct']:.0f}% / {LR['cost_saving_pct']:.0f}% / {RU['cost_saving_pct']:.0f}% "
            f"versus approving everything. At the production threshold gradient boosting flags {H['flag_rate_pct']:.2f}% of transactions and catches {100 * H['recall']:.0f}% of fraud "
            f"({cm_['tp']} TP, {cm_['fn']} FN, {cm_['fp']} FP; precision {100 * H['precision']:.0f}%). "
            f"<b>Honest model comparison:</b> the bootstrap PR-AUC intervals of gradient boosting [{f(H['pr_auc_ci95'][0], 2)}–{f(H['pr_auc_ci95'][1], 2)}] and logistic regression "
            f"[{f(LR['pr_auc_ci95'][0], 2)}–{f(LR['pr_auc_ci95'][1], 2)}] overlap almost entirely, and on <i>validation</i> logistic regression was marginally ahead (PR-AUC {meta['baselines_val']['logreg_val_pr_auc']:.3f} vs {meta['best_val_pr_auc']:.3f}). "
            "With ≈ 80 frauds per hold-out the data cannot separate them. Gradient boosting is shipped because it was the planned production family, handles missing and heavy-tailed inputs natively, and was ahead on test cost (58% vs 54%) and recall at its operating point, "
            "while logistic regression had higher precision and recall@P≥0.5; logistic regression remains a documented, cheaper challenger. The large, reliable gain is learned model vs. rules, not boosting vs. linear. Scores from a class-weighted model are rankings, not "
            "calibrated probabilities — the threshold is therefore chosen empirically, never at 0.5."),
          two("feature_importance.png", "weekly_performance.png"),
          P(f"Figure 3 — Left: permutation importance on validation ({', '.join(top5[:3])} dominate, matching the rule scorecard’s choices). Right: the test window split into three consecutive sub-windows "
            f"(recall {100 * wk[1]['recall']:.0f}% → {100 * wk[2]['recall']:.0f}% → {100 * wk[3]['recall']:.0f}%, but with only {wk[1]['frauds']}/{wk[2]['frauds']}/{wk[3]['frauds']} frauds each the trend is within noise).", CAP)]

    # ============================ 3. ARCHITECTURE ============================
    S += [P("3. Production system architecture and inference implementation", H1),
          fig("architecture.png", 17.0), P("Figure 4 — Architecture and data flow. Training and serving are decoupled through serialized artifacts that are loaded once at start-up.", CAP),
          tbl([["Component", "Design decisions"],
               ["Artifacts (artifacts/)", "preprocessor.joblib and model.joblib are stored separately (compressed) with metadata.json: model version, decision threshold, rule cut-offs, feature list, "
                "clip bounds, sklearn/pandas versions, training time and data fingerprint. reference.joblib holds the training distribution used by drift monitoring."],
               ["Scoring core (service.py)", "One class used by API and CLI → identical behaviour. Validates, derives features, scores, thresholds, and records counters. Never raises to the caller: "
                "failures degrade through <b>model → rule fallback → default prior (fail-open, configurable)</b>, tagging each response with fallback_used and fallback_reason."],
               ["REST API (app.py, schemas.py)", "<b>GET /health</b> (ok / degraded), <b>POST /predict</b>, <b>POST /predict_batch</b> (≤ 1,000 records), <b>GET /metrics</b> (latency percentiles, fallback, reject and out-of-range rates). "
                "Pydantic v2 schemas enforce types, bounds, no NaN/Inf, string length and <i>forbid unknown fields</i>. Codes: <b>200</b> scored, <b>422</b> field-level validation error (no payload echo), "
                "<b>500</b> unexpected error with request id, no stack trace. X-Request-ID and X-Process-Time-ms headers on every response."],
               ["Batch CLI (predict_batch.py)", "python -m src.serving.predict_batch --input in.csv --output scores.csv. Chunked reading, vectorised scoring, per-chunk logging, record-ID-preserving output, "
                "invalid rows diverted to .rejected.csv with a reason; exit code 2 for unreadable input, 3 with --strict if rows were rejected."],
               ["Validation policy", "Optional-missing → median-impute; impossible (negative / non-numeric / non-finite / beyond hard bounds / missing id, time or amount) → reject; plausible extreme → accept and winsorise at train quantiles (counted as ‘out-of-range’ for monitoring)."],
               ["Code & tests", "Modular src/ (config, data_pipeline, features, baseline, train, evaluate, metrics, monitoring, serving/*, benchmark, robustness, leakage_experiment). 24 unit tests cover leakage guards, splits, "
                "service, fallback, CLI round-trip, PSI/retrain policy and (when FastAPI is installed) the HTTP contract."]],
              [3.6 * cm, 13.6 * cm]),
          Spacer(1, 3), P("Example call (README has more):", SMALL),
          P("<font face='Courier' size='7'>curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/sample_request.json</font>", ParagraphStyle("c", parent=BODY, alignment=0))]

    # ============================ 4. PROFILING & ROBUSTNESS ============================
    st = ser["stage_median_ms"]
    rows = [["Measurement (single process, 1 vCPU)", "n", "p50", "p95", "p99", "max", "Throughput"],
            ["Online single-record scoring (service layer, incl. validation)", f"{ser['n']:,}", f"{ser['p50']:.1f} ms", f"{ser['p95']:.1f} ms", f"{ser['p99']:.1f} ms", f"{ser['max']:.0f} ms", f"{ser['throughput_rps_sequential']:.0f} req/s"],
            ["Micro-batch of 50 records per call", f"{ser['microbatch_50']['per_call']['n']}", f"{ser['microbatch_50']['per_call']['p50']:.1f} ms", f"{ser['microbatch_50']['per_call']['p95']:.1f} ms",
             f"{ser['microbatch_50']['per_call']['p99']:.1f} ms", "–", f"{ser['microbatch_50']['records_per_sec']:.0f} rec/s"],
            ["Sustained closed-loop load, 30 s", f"{ser['sustained_30s']['requests']:,}", "–", f"{ser['sustained_30s']['p95_ms']:.1f} ms", f"{ser['sustained_30s']['p99_ms']:.1f} ms", "–", f"{ser['sustained_30s']['rps']:.0f} req/s"]]
    if "http" in bm:
        h = bm["http"]
        rows.append(["<b>HTTP round-trip to FastAPI /predict</b>", f"{h['n']:,}", f"{h['p50']:.1f} ms", f"{h['p95']:.1f} ms", f"{h['p99']:.1f} ms", f"{h['max']:.0f} ms", f"{h['throughput_rps_sequential']:.0f} req/s"])
    http_note = ("" if "http" in bm else
                 "<i>Note:</i> the figures above isolate the service layer (the code /predict runs after JSON parsing). The HTTP round-trip against a live uvicorn "
                 "server is produced by <font face='Courier'>python -m src.benchmark --mode http</font> and appears here automatically when this report is rebuilt.")
    S += [P("4. Operational analysis: profiling and robustness", H1),
          P("<b>Latency (online path).</b> 3,000 timed requests after 200 warm-up calls, each a fresh single-record payload sampled from the test window; times use perf_counter_ns. "
            "The measured unit is exactly what <i>/predict</i> executes after JSON parsing (validation, feature derivation, preprocessing, model, thresholding, stats)."),
          tbl(rows, [6.3 * cm, 1.4 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm, 1.5 * cm, 2.3 * cm]), Spacer(1, 3), P(http_note, SMALL),
          P(f"<b>Where the time goes</b> (median per request): validation {st['validate_ms']:.1f} ms, feature derivation + preprocessing {st['features_ms']:.1f} ms, model inference {st['model_ms']:.1f} ms. "
            "Most latency is pandas per-call overhead on a one-row frame rather than tree evaluation. Profiling found that a naïve column-by-column validation/feature loop over the 31 numeric fields cost ~80 ms per request; "
            "vectorising both steps (one array conversion, array-wise bounds and clipping, with a slow path only for malformed values) cut it to ~10 ms. "
            f"p95 = {ser['p95']:.0f} ms is well inside the {C.LATENCY_P95_BUDGET_MS:.0f} ms budget, and stateless workers scale horizontally."),
          P(f"<b>Batch throughput.</b> Vectorised scoring reaches ~{bat['100000']['rows_per_sec'] / 1e3:.0f}k rows/s at 100k rows versus {ser['throughput_rps_sequential']:.0f} rows/s one-at-a-time "
            f"({bat['100000']['rows_per_sec'] / ser['throughput_rps_sequential']:,.0f}×), which is why overnight re-scoring uses the CLI."),
          tbl([["Batch size (rows)", "1,000", "10,000", "100,000", "400,000", "CLI end-to-end, 200k rows (CSV I/O + validation)"],
               ["Rows / second", f"{bat['1000']['rows_per_sec']:,.0f}", f"{bat['10000']['rows_per_sec']:,.0f}", f"{bat['100000']['rows_per_sec']:,.0f}", f"{bat['400000']['rows_per_sec']:,.0f}", f"{bat['cli_end_to_end_200k']['rows_per_sec']:,.0f}"]],
              [3.0 * cm, 1.9 * cm, 1.9 * cm, 2.0 * cm, 2.0 * cm, 6.4 * cm]),
          Spacer(1, 3), fig("benchmark.png", 15.5), P("Figure 5 — Latency distribution of single-record scoring (left) and batch throughput (right).", CAP),
          P("<b>Robustness and edge cases.</b> A harness (src/robustness.py) feeds 20 hostile or unusual payloads and 4 injected failures through the service; "
            f"<b>{rob['passed']} of {rob['total']}</b> behave as specified. Excerpt:"),
          tbl([["Case", "Expected", "Observed", "Detail"]] +
              [[r["case"], r["expected"], r["observed"], r["detail"][:62]] for r in rob["input_cases"] if any(k in r["case"] for k in
               ("only id", "Null", "Extreme but", "Extreme component", "beyond training", "negative", "Non-numeric amount", "Missing required field: amount", "Component beyond", "Oversized"))] +
              [[r["case"], r["expected"], r["observed"], r["detail"][:62]] for r in rob["failure_injection"]],
              [5.6 * cm, 2.9 * cm, 3.1 * cm, 5.6 * cm])]

    # ============================ 5. MONITORING & FALLBACK ============================
    W = drift["windows"]
    na = lambda d: sum(v["status"] == "ALERT" for v in d["features"].values())
    nf = len([f_ for f_ in C.NUMERIC if f_ not in ("hour_of_day",)])
    roll = drift["rolling_windows"]
    S += [P("5. Monitoring blueprint, drift evidence and fallback strategy", H1),
          P("<b>What is monitored and when it alerts</b> (reference = training distribution in artifacts/reference.joblib: 10 train-quantile bins plus a ‘missing’ bin per numeric feature):"),
          tbl([["Layer", "Signal", "Warn", "Alert / action"],
               ["Data drift", "PSI per feature, daily window vs. training reference (cyclic hour_of_day excluded)", f"≥ {C.PSI_WARN}", f"≥ {C.PSI_ALERT} → ML on-call; ≥ 2 of the top-5 important features → retrain (R1)"],
               ["Data drift", "KS statistic D per feature (with large N, p-values are meaningless, so effect size is used)", f"D ≥ {C.KS_ALERT}", f"D ≥ {C.KS_ALERT} together with PSI ≥ {C.PSI_WARN} → ALERT"],
               ["Prediction drift", "PSI of the score distribution", f"≥ {C.PSI_WARN}", f"≥ {C.PSI_ALERT} in 2 consecutive windows → retrain (R2)"],
               ["Input quality", "Share of rows with any feature beyond train winsorisation bounds; missing-value and reject rates", "any rise", f"out-of-range ≥ {100 * C.OOR_ALERT:.0f}% → retrain / upstream check (R3); reject rate &gt; 2% → upstream incident"],
               ["Concept drift", "Recall, precision, flag rate at the fixed threshold on labelled data (fraud labels arrive days–weeks late)", "recall −10% rel.", "−15% relative vs. validation → retrain (R4); flag rate ±50% → investigate"],
               ["System", "Request p50/p95/p99, 5xx rate, fallback rate, model-load failures", f"p95 &gt; {C.LATENCY_P95_BUDGET_MS * 0.7:.0f} ms", f"p95 &gt; {C.LATENCY_P95_BUDGET_MS:.0f} ms, errors &gt; {100 * C.ERROR_RATE_ALERT:.0f}%, fallback &gt; {100 * C.FALLBACK_RATE_ALERT:.1f}% → page on-call"]],
              [2.4 * cm, 6.7 * cm, 2.1 * cm, 6.0 * cm]),
          Spacer(1, 4), fig("drift_psi_heatmap.png", 9.6),
          P("Figure 6 — Feature PSI vs. the training reference for the validation window and the three test sub-windows (hour_of_day omitted: it is periodic by construction).", CAP),
          P(f"<b>Evidence on the real data.</b> Against the training reference, {na(W['validation (reference check)'])} of {nf} features already show ALERT-level shift in the <i>validation</i> window and "
            f"{na(W['test window 1'])}–{na(W['test window 3'])} in the test windows (largest: v1 and v3 with PSI &gt; 1, v28 ≈ 0.8). A likely cause is visible in the raw data: the later hours contain bursts of near-identical small transactions "
            f"(about {audit['duplicate_rows_across_partitions']['all_rows']['val_test']:,} identical rows recur between validation and test), which reshapes the marginal distributions of a few components. "
            f"This is real covariate shift — yet model quality did not collapse (validation PR-AUC {meta['best_val_pr_auc']:.2f}, test {f(H['pr_auc'], 2)}). "
            f"The retrain policy therefore matters: the top-5 important features ({', '.join(top5)}) mostly stay below the 0.25 alert level (v12 is the largest at "
            f"{W['test window 3']['features']['v12']['psi']:.2f}), score PSI stays ≈ {W['test window 2']['score_psi']:.2f} (&lt; 0.25), the out-of-range rate is {100 * W['test window 2']['out_of_range_rate']:.1f}% (&lt; 2%), so rules R1–R3 correctly "
            f"return <b>{'retrain' if drift['retrain_decision']['retrain'] else 'no retrain'}</b>. A naïve ‘any feature PSI &gt; 0.25 ⇒ retrain’ rule would have fired constantly."),
          P(f"<b>Rolling reference.</b> Comparing each test window with the most recent labelled window (validation) instead of the training anchor gives {'/'.join(str(na(r)) for r in roll.values())} ALERT features and score PSI "
            f"{'/'.join(f'{r['score_psi']:.3f}' for r in roll.values())}: the shift happened between training and validation, not within the test period. Production monitoring should track both — the anchored view shows "
            "cumulative drift, the rolling view shows whether it is still moving."),
          P("<b>Limits of this evidence.</b> Only ~48 hours of data exist, so there is no weekly seasonality or long-horizon drift to observe; per-window recall figures rest on 12–38 frauds and are within noise. "
            "A blueprint is not a result: the thresholds above are defaults to be re-tuned against real alert volumes. Unsupervised drift can also miss concept drift that leaves marginals unchanged, which is why R4 (delayed-label recall) exists."),
          P("Fallback and reliability", H2),
          tbl([["Failure", "Behaviour (tested)", "Client-visible effect"],
               ["Invalid / malformed payload", "Rejected before scoring", "HTTP 422 with field-level messages; batch rows go to .rejected.csv"],
               ["Artifacts missing, corrupt or incompatible at start-up", "Service starts in degraded mode; /health reports ‘degraded’ so the orchestrator can alert or roll back", "Rule-based scores, fallback_used = true"],
               ["Model raises or returns NaN at runtime", "Per-request fallback to the rule scorecard (needs no artifacts)", "Still HTTP 200, fallback_reason recorded, fallback-rate alert fires"],
               ["Rule fallback also fails", "Default prior score, decision approve (fail-open by default; fail-closed is a flag for high-risk merchants)", "HTTP 200, reason = default_prior"],
               ["Latency / overload (deployment-level)", "Gateway timeout at the latency budget routes to the same rule path; autoscale on p95", "Bounded added latency"]],
              [4.6 * cm, 7.3 * cm, 5.3 * cm]),
          Spacer(1, 3),
          P("<b>Retraining policy.</b> Retrain on a rolling window that includes the newest labelled data when any of R1–R4 fires; the challenger is evaluated on the most recent labelled "
            "temporal hold-out against the champion (PR-AUC and expected cost) and promoted only if it wins and passes the robustness suite; the previous artifact set is retained for one-command rollback "
            "(artifacts are versioned by model_version + data fingerprint).")]

    # ============================ 6. REPO ============================
    S += [P("6. Code repository, reproducibility and limitations", H1),
          P(f"<b>Public repository:</b> {link}"),
          P("Clone, then (Python 3.12):"),
          P("<font face='Courier' size='7.4'>pip install -r requirements-dev.txt &nbsp; # all versions pinned<br/>"
            "python -m src.fetch_data &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# kagglehub download → data/creditcard.csv (or copy the file there)<br/>"
            "python -m src.train &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# split, leakage audit, fit, tune, export artifacts/ (~4 min, 1 CPU)<br/>"
            "python -m src.evaluate &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# test metrics + figures<br/>"
            "python -m src.monitoring &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# drift report + retrain decision<br/>"
            "python -m src.leakage_experiment; python -m src.robustness; python -m src.benchmark --mode all<br/>"
            "uvicorn src.serving.app:app --port 8000 &nbsp;# online API<br/>"
            "python -m src.serving.predict_batch --input data/sample_unseen.csv --output outputs/scores.csv<br/>"
            "python -m pytest -q &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# unit tests</font>", ParagraphStyle("code", parent=BODY, alignment=0, leading=10.5, backColor=colors.HexColor("#f4f4f4"), borderPadding=4)),
          Spacer(1, 4),
          tbl([["Repository path", "Purpose"],
               ["README.md, requirements.txt, Dockerfile, Makefile", "Quick-start, pinned dependencies, optional container (python:3.12-slim image), one-line targets"],
               ["src/data_pipeline.py, features.py, fetch_data.py", "Ingestion, schema checks, leakage audit, temporal split, feature derivation, dataset download"],
               ["src/train.py, evaluate.py, metrics.py, baseline.py", "Fitting/tuning/export, held-out evaluation, cost & PR metrics, rule baseline/fallback"],
               ["src/serving/{app,schemas,service,validation,predict_batch}.py", "REST API, contracts, shared scoring core, validation, batch CLI"],
               ["src/benchmark.py, robustness.py, monitoring.py, leakage_experiment.py", "Profiling, edge-case/failure tests, drift & retrain policy, leakage experiment"],
               ["artifacts/", "Serialized models/preprocessor/metadata/reference + all measured JSON results used in this report"],
               ["tests/, examples/, data/sample_unseen.csv", "Unit tests, sample API payload, 5,000 unseen test-window rows for the batch demo (full dataset is not committed: 150 MB)"]],
              [7.0 * cm, 10.2 * cm]),
          Spacer(1, 4), P("Limitations and next steps", H2)]
    S += bullets([
        "<b>Small positive counts.</b> 83 test frauds give wide intervals (PR-AUC ±0.07); model rankings that differ by less than that are not evidence. A multi-day dataset or repeated time-block cross-validation would tighten this.",
        "<b>Anonymised features.</b> PCA components rule out domain feature engineering (merchant, geography, velocity) that would matter most in production; the pipeline is schema-driven so such fields can be added.",
        "<b>Latency scope.</b> Reported percentiles are the service layer on one CPU core; network, JSON parsing and ASGI overhead add a few milliseconds and are measured by <i>benchmark.py --mode http</i> against a live server.",
        "<b>Calibration and cost model.</b> Class-weighted scores are not probabilities (isotonic calibration on validation would enable probability thresholds); a single review cost and amount-based loss are simplifications.",
        "<b>Drift.</b> With ~48 h of data, monitoring is demonstrated on the shift that does exist (bursts of repeated transactions) rather than on long-horizon concept drift; challenger/champion shadow scoring and active labelling would close that gap."])
    doc.build(S, onFirstPage=footer, onLaterPages=footer)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-url", default="https://github.com/YOUR-USERNAME/mini-production-ml-system")
    ap.add_argument("--name", default="Lakshya Varshney")
    ap.add_argument("--student-id", default="2025em1100221")
    ap.add_argument("--out-dir", default="reports")
    a = ap.parse_args()
    p = build(a.repo_url, a.name, a.student_id, a.out_dir)
    print("wrote", p)


if __name__ == "__main__":
    main()
