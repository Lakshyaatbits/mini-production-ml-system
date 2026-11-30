"""Empirical latency / throughput profiling -> artifacts/benchmark.json (+ figures).

Modes
  service : in-process single-record latency of ScoringService.predict_records (what /predict executes)
  batch   : vectorised throughput (rows/s) for several batch sizes + end-to-end CLI throughput
  http    : real HTTP round-trips against a running API (start `uvicorn src.serving.app:app` first)
Usage:  python -m src.benchmark --mode all|service|batch|http [--n 3000] [--url http://127.0.0.1:8000]
"""
import argparse
import json
import logging
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data_pipeline as D
from .plotting import PALETTE, plt, save, style
from .serving.predict_batch import run as run_cli
from .serving.service import ScoringService

log = logging.getLogger("benchmark")
DROP = [C.TARGET]


def pct(a, q):
    return float(np.percentile(a, q))


def summarize(lat_ms):
    a = np.asarray(lat_ms)
    return dict(n=len(a), mean=float(a.mean()), p50=pct(a, 50), p95=pct(a, 95), p99=pct(a, 99), max=float(a.max()),
                throughput_rps_sequential=1000.0 / float(a.mean()))


def json_records(df):
    out = []
    for r in df.drop(columns=[c for c in DROP if c in df.columns]).to_dict("records"):
        out.append({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()})
    return out


def bench_service(test, n, warmup=200):
    svc = ScoringService()
    recs = json_records(test.sample(n + warmup, random_state=C.SEED))
    for r in recs[:warmup]:
        svc.predict_records([r])
    lat = []
    for r in recs[warmup:]:
        t = time.perf_counter_ns()
        svc.predict_records([r])
        lat.append((time.perf_counter_ns() - t) / 1e6)
    res = summarize(lat)
    # stage breakdown (median over 300 calls)
    st = {"validate_ms": [], "features_ms": [], "model_ms": [], "total_ms": []}
    for r in recs[:300]:
        svc.predict_records([r])
        for k in st:
            st[k].append(svc.last_timings.get(k, np.nan))
    res["stage_median_ms"] = {k: float(np.nanmedian(v)) for k, v in st.items()}
    # micro-batch of 50 records per call (what /predict_batch executes)
    mb = []
    chunks = [recs[i:i + 50] for i in range(0, 2500, 50)]
    for ch in chunks:
        t = time.perf_counter_ns()
        svc.predict_records(ch)
        mb.append((time.perf_counter_ns() - t) / 1e6)
    res["microbatch_50"] = dict(per_call=summarize(mb), records_per_sec=float(50_000 / np.mean(mb)))
    # sustained load: 30 s closed loop
    t_end, cnt, t0, lat_l = time.time() + 30, 0, time.time(), []
    while time.time() < t_end:
        t = time.perf_counter_ns()
        svc.predict_records([recs[warmup + cnt % n]])
        lat_l.append((time.perf_counter_ns() - t) / 1e6)
        cnt += 1
    res["sustained_30s"] = dict(requests=cnt, rps=cnt / (time.time() - t0), p95_ms=pct(lat_l, 95), p99_ms=pct(lat_l, 99))
    res["lat_samples_ms"] = [round(x, 3) for x in lat]
    return res


def bench_batch(test, df_full):
    svc = ScoringService()
    out = {}
    raw = test.drop(columns=[c for c in DROP if c in test.columns])
    for size in (1_000, 10_000, 100_000, 400_000):
        frame = raw.sample(size, replace=size > len(raw), random_state=C.SEED).reset_index(drop=True)
        times = []
        for _ in range(3):
            t = time.perf_counter()
            svc.predict_frame(frame)
            times.append(time.perf_counter() - t)
        out[str(size)] = dict(seconds=float(np.median(times)), rows_per_sec=float(size / np.median(times)))
        log.info("batch %7d rows: %.0f rows/s", size, out[str(size)]["rows_per_sec"])
    with tempfile.TemporaryDirectory() as d:                     # end-to-end CLI incl. CSV I/O + validation
        inp = Path(d) / "in.csv"
        raw.sample(200_000, replace=True, random_state=C.SEED).assign(
            transaction_id=lambda x: [f"B{i:07d}" for i in range(len(x))]).to_csv(inp, index=False)
        s = run_cli(inp, Path(d) / "out.csv", C.ARTIFACT_DIR, 100_000, None)
        out["cli_end_to_end_200k"] = s
    return out


def bench_http(test, url, n, warmup=100):
    import requests
    sess = requests.Session()
    h = sess.get(f"{url}/health", timeout=5).json()
    recs = json_records(test.sample(n + warmup, random_state=C.SEED))
    for r in recs[:warmup]:
        sess.post(f"{url}/predict", json=r, timeout=10)
    lat, bad = [], 0
    for r in recs[warmup:]:
        t = time.perf_counter_ns()
        resp = sess.post(f"{url}/predict", json=r, timeout=10)
        lat.append((time.perf_counter_ns() - t) / 1e6)
        bad += resp.status_code != 200
    res = summarize(lat)
    res.update(errors=bad, health=h)
    res["lat_samples_ms"] = [round(x, 3) for x in lat]
    return res


def figures(bm):
    style()
    ser = bm.get("service")
    if not ser:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    lat = np.array(ser["lat_samples_ms"])
    ax = axes[0]
    ax.hist(lat, bins=60, color=PALETTE["model"], alpha=0.85)
    for q, col in [(50, PALETTE["ok"]), (95, PALETTE["logreg"]), (99, PALETTE["accent"])]:
        v = np.percentile(lat, q)
        ax.axvline(v, color=col, lw=1.2, label=f"p{q} = {v:.1f} ms")
    ax.set_xlabel("Single-record latency (ms)"); ax.set_ylabel("Requests"); ax.set_title("Online scoring latency (service layer)")
    ax.legend(frameon=False)
    ax = axes[1]
    if "batch" in bm:
        sizes = [k for k in bm["batch"] if k.isdigit()]
        ax.bar([f"{int(s):,}" for s in sizes], [bm["batch"][s]["rows_per_sec"] / 1e3 for s in sizes], color=PALETTE["model"])
        ax.set_xlabel("Batch size (rows)"); ax.set_ylabel("Throughput (k rows/s)"); ax.set_title("Vectorised batch throughput")
    save(fig, "benchmark.png")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="all", choices=["all", "service", "batch", "http"])
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    path = C.ARTIFACT_DIR / "benchmark.json"
    bm = json.loads(path.read_text()) if path.exists() else {}
    _, _, test = D.temporal_split(D.load_raw())
    if a.mode in ("all", "service"):
        bm["service"] = bench_service(test, a.n)
        s = bm["service"]
        log.info("service p50=%.1f p95=%.1f p99=%.1f ms", s["p50"], s["p95"], s["p99"])
    if a.mode in ("all", "batch"):
        bm["batch"] = bench_batch(test, None)
    if a.mode == "http":
        bm["http"] = bench_http(test, a.url, a.n)
        log.info("http p50=%.1f p95=%.1f p99=%.1f ms", bm["http"]["p50"], bm["http"]["p95"], bm["http"]["p99"])
    bm["environment"] = dict(python=sys.version.split()[0], platform=sys.platform,
                             cpu_count=__import__("os").cpu_count(), note="single process, single-threaded client")
    D.dump_json(bm, path)
    figures(bm)


if __name__ == "__main__":
    main()
