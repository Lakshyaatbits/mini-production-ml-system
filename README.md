# Mini Production ML System — Card-Transaction Fraud Detection

End-to-end, reproducible ML system (BITS Pilani Digital · ML Model Engineering, Option B):
leak-free preprocessing → class-weighted gradient boosting + cost-optimal threshold → serialized artifacts →
**FastAPI** online scoring and a **batch CLI** → latency/throughput profiling → robustness tests → drift monitoring.

> **Data.** Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB / Worldline):
> 284,807 transactions over ~48 h, 492 frauds (0.173 %), columns `Time`, `V1..V28` (PCA-anonymised), `Amount`, `Class`.
> The 150 MB CSV is **not committed** — fetch it as shown below. `data/sample_unseen.csv` (5,000 unseen test-window rows)
> is committed for the batch demo.

## Quick start (Python 3.12)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # all versions pinned

python -m src.fetch_data                     # kagglehub download -> data/creditcard.csv  (or copy the CSV there yourself)
python -m src.train                          # split + leakage audit + fit + tune + export artifacts/  (~4 min, 1 CPU)
python -m src.evaluate                       # held-out test metrics + figures (artifacts/metrics.json, reports/figures/)
python -m src.monitoring                     # weekly drift report + retrain decision
python -m src.leakage_experiment             # temporal vs random split vs leaky feature
python -m src.robustness                     # 24 edge-case / failure-injection checks
python -m src.benchmark --mode all           # latency percentiles + batch throughput
python -m pytest -q                          # unit tests (API tests auto-skip if fastapi/httpx missing)
```
`make all` runs the whole chain. Pre-built `artifacts/` are committed so the API/CLI work immediately after cloning.

## Online path — FastAPI
```bash
uvicorn src.serving.app:app --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/sample_request.json
curl localhost:8000/metrics           # latency p50/p95/p99, fallback / reject / unseen-category rates
```
| Endpoint | Purpose | Codes |
|---|---|---|
| `GET /health` | `ok` or `degraded` (artifacts missing → rule fallback) | 200 |
| `POST /predict` | one transaction → `fraud_score`, `decision` (review/approve), `fallback_used` | 200, 422 |
| `POST /predict_batch` | ≤ 1000 transactions | 200, 422 |
| `GET /metrics` | operational counters | 200 |

Required fields: `transaction_id`, `time_seconds`, `amount`; optional: `v1`..`v28` (median-imputed if absent).
Pydantic enforces types, bounds, no NaN/Inf, max string length and **rejects unknown fields** (HTTP 422, field-level messages).
Unexpected errors return a generic 500 with a request id. Optional env vars: `ARTIFACT_DIR`, `FRAUD_THRESHOLD`, `LOG_LEVEL`.

**HTTP-level latency:** start the server, then `python -m src.benchmark --mode http --n 3000`
(writes `artifacts/benchmark.json`; rebuild the report to include the row).

## Batch path
```bash
python -m src.serving.predict_batch --input data/sample_unseen.csv --output outputs/scores.csv
```
Chunked CSV → vectorised scoring → `transaction_id, fraud_score, decision, threshold, model_version, fallback_used, fallback_reason`.
Invalid rows go to `outputs/scores.rejected.csv` with a reason. Exit codes: 0 ok · 2 unreadable input · 3 (`--strict`) rows rejected.

## Design summary
* **Split:** strict temporal cut-offs on `Time` (65 / 17.5 / 17.5 %), asserted; preprocessing fitted on train only; threshold & hyper-parameters tuned on validation; test scored once.
* **Imbalance:** class-weighted loss + cost-optimal threshold (missed-fraud amount + review cost); no oversampling.
* **Metrics:** PR-AUC, Recall@Precision, F1-macro, expected cost — never accuracy.
* **Fallback ladder:** model → interpretable rule score → default prior (fail-open, configurable). Model/artifact failures never become 5xx.
* **Monitoring:** PSI + KS per feature, score PSI, out-of-range input rate, delayed-label recall; alert/retrain rules R1–R4 in `src/monitoring.py`.

## Layout
```
src/  config · data_pipeline · features · baseline · train · evaluate · metrics · monitoring · benchmark · robustness
      leakage_experiment · build_report · fetch_data · plotting
      serving/ app · schemas · service · validation · predict_batch
tests/  artifacts/ (models, preprocessor, metadata, reference, measured JSON)  reports/ (PDF + figures)  examples/  data/
```

## Docker (optional)
```bash
docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```

## Rebuild the PDF report
```bash
python -m src.build_report --repo-url https://github.com/<you>/mini-production-ml-system \
       --name "Your Name" --student-id <ID>
```
