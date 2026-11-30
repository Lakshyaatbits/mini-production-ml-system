"""Batch scoring CLI.

Example:
    python -m src.serving.predict_batch --input data/sample_unseen.csv --output outputs/scores.csv

Reads CSV in chunks, validates every row (rejects go to <output>.rejected.csv with a reason),
scores the valid rows with vectorised inference and writes transaction_id, fraud_score, decision,
fallback info.  Exit codes: 0 ok | 2 bad input/arguments | 3 completed but some rows rejected (with --strict).
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from .. import config as C
from .service import ScoringService
from .validation import validate_frame

log = logging.getLogger("predict_batch")


def run(inp: Path, out: Path, artifact_dir: Path, chunksize: int, threshold: float | None, strict: bool = False) -> dict:
    if not inp.exists():
        log.error("input file not found: %s", inp)
        sys.exit(2)
    svc = ScoringService(artifact_dir, threshold=threshold)
    if not svc.ready:
        log.warning("model unavailable (%s) -> scoring with rule-based fallback only", svc.load_error)
    out.parent.mkdir(parents=True, exist_ok=True)
    rej_path = out.with_suffix(".rejected.csv")
    for p in (out, rej_path):
        p.unlink(missing_ok=True)

    t0 = time.perf_counter()
    n_in = n_ok = n_rej = n_fb = n_flag = 0
    first_out = first_rej = True
    try:
        reader = pd.read_csv(inp, chunksize=chunksize, dtype={C.ID_COL: str})
        for i, chunk in enumerate(reader):
            t_c = time.perf_counter()
            err = validate_frame(chunk)
            ok = err == ""
            if (~ok).any():
                rej = chunk.loc[~ok, [c for c in (C.ID_COL,) if c in chunk.columns]].copy()
                rej["error"] = err[~ok]
                rej.to_csv(rej_path, mode="a", header=first_rej, index=False)
                first_rej = False
            if ok.any():
                res = svc.predict_frame(chunk[ok])
                res.to_csv(out, mode="a", header=first_out, index=False)
                first_out = False
                n_fb += int(res["fallback_used"].sum())
                n_flag += int((res["decision"] == "review").sum())
            n_in += len(chunk)
            n_ok += int(ok.sum())
            n_rej += int((~ok).sum())
            log.info("chunk %d: %d rows (%d rejected) in %.2fs", i, len(chunk), int((~ok).sum()), time.perf_counter() - t_c)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        log.error("could not parse input CSV: %s", exc)
        sys.exit(2)
    dt = time.perf_counter() - t0
    summary = dict(rows_in=n_in, rows_scored=n_ok, rows_rejected=n_rej, rows_fallback=n_fb, flagged=n_flag,
                   seconds=round(dt, 3), rows_per_sec=round(n_in / dt, 1) if dt > 0 else None)
    log.info("DONE %s", summary)
    if strict and n_rej:
        sys.exit(3)
    return summary


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", default=Path("outputs/scores.csv"), type=Path)
    ap.add_argument("--artifact-dir", default=C.ARTIFACT_DIR, type=Path)
    ap.add_argument("--chunksize", default=100_000, type=int)
    ap.add_argument("--threshold", default=None, type=float, help="override the stored decision threshold")
    ap.add_argument("--strict", action="store_true", help="exit 3 if any row was rejected")
    a = ap.parse_args(argv)
    return run(a.input, a.output, a.artifact_dir, a.chunksize, a.threshold, a.strict)


if __name__ == "__main__":
    main()
