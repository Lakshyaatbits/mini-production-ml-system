"""Framework-agnostic scoring service shared by the REST API and the batch CLI.

Responsibilities: load artifacts once (decoupled from training code), validate, score,
and degrade gracefully:
    level 0  model score (HistGradientBoosting)
    level 1  rule-based fallback score  (needs no artifacts)
    level 2  default prior score, decision 'approve' (fail-open; configurable)
"""
import json
import logging
import threading
import time
from collections import Counter, deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import config as C
from ..baseline import DEFAULT_RULES, rule_score
from .validation import validate_frame

log = logging.getLogger("service")


class ServiceStats:
    """Thread-safe operational counters + rolling latency window (exposed on /metrics)."""

    def __init__(self, window: int = 10_000):
        self._lock = threading.Lock()
        self.latencies_ms = deque(maxlen=window)
        self.counts = Counter()
        self.oor = 0

    def record(self, n=0, rejected=0, fallback=0, latency_ms=None, oor=0):
        with self._lock:
            self.counts["records"] += n
            self.counts["rejected"] += rejected
            self.counts["fallback"] += fallback
            self.counts["calls"] += 1
            if latency_ms is not None:
                self.latencies_ms.append(latency_ms)
            self.oor += oor

    def snapshot(self) -> dict:
        with self._lock:
            lat = np.array(self.latencies_ms) if self.latencies_ms else np.array([np.nan])
            rec = max(self.counts["records"], 1)
            return dict(
                records=self.counts["records"], calls=self.counts["calls"],
                rejected=self.counts["rejected"], fallback=self.counts["fallback"],
                rejected_rate=self.counts["rejected"] / rec, fallback_rate=self.counts["fallback"] / rec,
                out_of_range_rate=self.oor / rec,
                latency_ms=dict(p50=float(np.nanpercentile(lat, 50)), p95=float(np.nanpercentile(lat, 95)),
                                p99=float(np.nanpercentile(lat, 99))),
            )


class ScoringService:
    def __init__(self, artifact_dir=C.ARTIFACT_DIR, threshold: float | None = None, fail_open: bool = True):
        self.artifact_dir = Path(artifact_dir)
        self.fail_open = fail_open
        self.stats = ServiceStats()
        self.preprocessor = self.model = None
        self.metadata, self.load_error = {}, None
        self.last_timings = {}
        self._load()
        self.threshold = threshold if threshold is not None else self.metadata.get("threshold")
        self.prior = float(self.metadata.get("train_fraud_rate", 0.008))
        self.version = self.metadata.get("model_version", "unavailable")
        self.rules = [tuple(r) for r in self.metadata.get("rules", DEFAULT_RULES)]
        self.rule_flag_at = int(self.metadata.get("rule_flag_at", 1))
        self.rule_threshold = self.rule_flag_at / len(self.rules) - 1e-9

    # ------------------------------------------------------------------ loading
    def _load(self):
        try:
            self.metadata = json.loads((self.artifact_dir / "metadata.json").read_text())
            self.preprocessor = joblib.load(self.artifact_dir / "preprocessor.joblib")
            self.model = joblib.load(self.artifact_dir / "model.joblib")
        except Exception as exc:                      # missing / corrupt / incompatible artifacts
            self.preprocessor = self.model = None
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.error("artifact load failed -> running in DEGRADED (rule fallback) mode: %s", self.load_error)

    @property
    def ready(self) -> bool:
        return self.model is not None and self.preprocessor is not None and self.threshold is not None

    def health(self) -> dict:
        return dict(status="ok" if self.ready else "degraded", model_loaded=self.ready,
                    model_version=self.version, threshold=self.threshold,
                    fallback_available=True, detail=self.load_error)

    # ------------------------------------------------------------------ scoring
    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorised scoring of a (pre-validated) frame. Never raises: degrades instead."""
        n = len(df)
        scores = np.full(n, np.nan)
        reason = np.full(n, None, dtype=object)
        oor_n = 0
        t0 = time.perf_counter()
        if self.ready and n:
            try:
                feats, oor = self.preprocessor.named_steps["features"].transform_with_flags(df)
                oor_n = int(oor.sum())
                t1 = time.perf_counter()
                X = self.preprocessor.named_steps["columns"].transform(feats)
                scores = self.model.predict_proba(X)[:, 1].astype(float)
                self.last_timings.update(features_ms=(t1 - t0) * 1e3, model_ms=(time.perf_counter() - t1) * 1e3)
            except Exception as exc:
                log.exception("model scoring failed; falling back to rules")
                scores = np.full(n, np.nan)
                reason[:] = f"model_error:{type(exc).__name__}"
        elif not self.ready:
            reason[:] = "model_unavailable"
        thr = np.full(n, self.threshold if self.threshold is not None else self.rule_threshold)

        bad = ~np.isfinite(scores)
        reason[bad & (reason == None)] = "non_finite_score"            # noqa: E711
        decision_fail_open = False
        if bad.any():
            try:
                scores[bad] = rule_score(df.loc[bad] if n else df, self.rules)
                thr[bad] = self.rule_threshold
                reason[bad] = [f"{r}->rule_fallback" for r in reason[bad]]
            except Exception:
                log.exception("rule fallback failed; using default prior")
                scores[bad], thr[bad] = self.prior, np.inf if self.fail_open else -np.inf
                reason[bad] = [f"{r}->default_prior" for r in reason[bad]]
                decision_fail_open = True
        flag = scores >= thr
        out = pd.DataFrame({
            C.ID_COL: df[C.ID_COL].to_numpy() if C.ID_COL in df.columns else np.arange(n),
            "fraud_score": np.round(scores, 6),
            "decision": np.where(flag, "review", "approve"),
            "threshold": np.round(thr, 6),
            "model_version": self.version,
            "fallback_used": bad,
            "fallback_reason": reason,
        }, index=df.index)
        self._oor_last = oor_n
        return out

    def predict_records(self, records: list) -> list:
        """List of JSON-like dicts -> list of result dicts (invalid rows get status='rejected')."""
        t0 = time.perf_counter()
        df = pd.DataFrame.from_records(records) if records else pd.DataFrame()
        errors = validate_frame(df) if len(df) else pd.Series(dtype=object)
        t1 = time.perf_counter()
        ok = (errors == "").to_numpy()
        results = [None] * len(records)
        scored = self.predict_frame(df[ok]) if ok.any() else None
        if scored is not None:
            for pos, rec in zip(np.flatnonzero(ok), scored.to_dict("records")):
                rec["fallback_used"] = bool(rec["fallback_used"])
                results[pos] = dict(rec, status="scored")
        for pos in np.flatnonzero(~ok):
            rid = records[pos].get(C.ID_COL) if isinstance(records[pos], dict) else None
            results[pos] = dict(transaction_id=None if rid is None else str(rid)[:C.MAX_STR_LEN],
                                status="rejected", error=errors.iloc[pos])
        total_ms = (time.perf_counter() - t0) * 1e3
        self.last_timings.update(validate_ms=(t1 - t0) * 1e3, total_ms=total_ms)
        n_fb = int(sum(r.get("fallback_used", False) for r in results))
        self.stats.record(n=len(records), rejected=int((~ok).sum()), fallback=n_fb, latency_ms=total_ms,
                          oor=getattr(self, "_oor_last", 0))
        return results
