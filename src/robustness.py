"""Edge-case and failure-mode harness for the scoring service -> artifacts/robustness.json."""
import copy
import logging
import tempfile

import numpy as np

from . import config as C
from . import data_pipeline as D
from .serving.service import ScoringService

log = logging.getLogger("robustness")

BASE = {"transaction_id": "T1", "time_seconds": 150000.0, "amount": 42.5,
        **{v: 0.1 * ((i % 5) - 2) for i, v in enumerate(C.V_COLS)}}


def case(**kw):
    r = copy.deepcopy(BASE)
    r.update(kw)
    return r


def run(svc: ScoringService):
    cases = [
        ("Baseline valid record", "scored", case()),
        ("Missing optional fields (only id, time, amount)", "scored", {k: BASE[k] for k in C.REQUIRED_FIELDS}),
        ("Null / NaN values in v-features", "scored", case(v1=None, v14=float("nan"), v20=None)),
        ("Numeric strings ('12.5') coerced", "scored", case(amount="12.5")),
        ("Extreme but plausible amount (500,000)", "scored", case(amount=5e5)),
        ("Extreme component values (|v| = 900)", "scored", case(v14=-900.0, v4=900.0)),
        ("Zero amount", "scored", case(amount=0)),
        ("Time beyond training horizon (10x)", "scored", case(time_seconds=1.7e6)),
        ("Impossible amount (negative)", "rejected", case(amount=-10)),
        ("Impossible amount (> hard bound 1e7)", "rejected", case(amount=2e7)),
        ("Non-numeric amount ('abc')", "rejected", case(amount="abc")),
        ("Infinite amount", "rejected", case(amount=float("inf"))),
        ("Component beyond hard bound (1e6)", "rejected", case(v3=1e6)),
        ("Non-numeric component ('n/a')", "rejected", case(v7="n/a")),
        ("Missing required field: amount", "rejected", {k: BASE[k] for k in (C.ID_COL, C.TIME_COL)}),
        ("Missing required field: time_seconds", "rejected", {k: BASE[k] for k in (C.ID_COL, "amount")}),
        ("Negative time_seconds", "rejected", case(time_seconds=-5)),
        ("Empty transaction_id", "rejected", case(transaction_id="")),
        ("Oversized transaction_id (10k chars)", "rejected", case(transaction_id="x" * 10_000)),
        ("Null amount", "rejected", case(amount=None)),
    ]
    rows = []
    for name, expected, rec in cases:
        try:
            res = svc.predict_records([rec])[0]
            observed = res["status"]
            detail = res.get("error") or f"score={res['fraud_score']:.4f}, decision={res['decision']}"
        except Exception as exc:                                  # must never happen
            observed, detail = "CRASH", f"{type(exc).__name__}: {exc}"
        rows.append(dict(case=name, expected=expected, observed=observed, ok=observed == expected, detail=detail))

    # ---- failure injection -------------------------------------------------------------------
    class Boom:
        def predict_proba(self, X):
            raise RuntimeError("simulated model failure")

    class NaNModel:
        def predict_proba(self, X):
            return np.full((len(X), 2), np.nan)

    inj = []
    good = svc.model
    for name, mdl in [("Model raises at inference", Boom()), ("Model returns NaN scores", NaNModel())]:
        svc.model = mdl
        res = svc.predict_records([case()])[0]
        inj.append(dict(case=name, expected="fallback", observed="fallback" if res.get("fallback_used") else res["status"],
                        ok=bool(res.get("fallback_used")), detail=f"{res['fallback_reason']}; score={res['fraud_score']:.3f}"))
    svc.model = good
    with tempfile.TemporaryDirectory() as d:                       # artifacts missing entirely
        deg = ScoringService(d)
        res = deg.predict_records([case()])[0]
        inj.append(dict(case="Artifacts missing/corrupt at start-up", expected="degraded + fallback",
                        observed=f"{deg.health()['status']} + {'fallback' if res.get('fallback_used') else res['status']}",
                        ok=deg.health()["status"] == "degraded" and bool(res.get("fallback_used")),
                        detail=f"/health -> {deg.health()['status']}; {res['fallback_reason']}"))
    # rule fallback itself failing -> default prior (fail-open)
    import src.serving.service as S
    orig = S.rule_score
    S.rule_score = lambda df: (_ for _ in ()).throw(RuntimeError("rule failure"))
    svc.model = Boom()
    res = svc.predict_records([case()])[0]
    S.rule_score, svc.model = orig, good
    inj.append(dict(case="Model AND rule fallback both fail", expected="default prior, approve",
                    observed=f"{res['fallback_reason'].split('->')[-1]}, {res['decision']}",
                    ok=res["fallback_reason"].endswith("default_prior") and res["decision"] == "approve",
                    detail=f"score={res['fraud_score']:.4f} (training fraud rate)"))
    out = dict(input_cases=rows, failure_injection=inj,
               passed=sum(r["ok"] for r in rows + inj), total=len(rows) + len(inj))
    D.dump_json(out, C.ARTIFACT_DIR / "robustness.json")
    for r in rows + inj:
        log.info("%-5s %-48s -> %s", "PASS" if r["ok"] else "FAIL", r["case"], r["detail"][:70])
    log.info("%d/%d passed", out["passed"], out["total"])
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(ScoringService())
