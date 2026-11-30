"""FastAPI online-scoring service.

Run:  uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
Endpoints: GET /health, POST /predict, POST /predict_batch, GET /metrics
Error contract: 422 malformed/invalid payload (field-level messages), 500 unexpected error
(generic body + request id), model failures never surface as 5xx - they degrade to the rule fallback.
"""
import logging
import os
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .. import config as C
from .schemas import (BatchRequest, BatchResponse, HealthResponse, PredictionResponse, TransactionRequest)
from .service import ScoringService

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")

_thr = os.getenv("FRAUD_THRESHOLD")
service = ScoringService(
    artifact_dir=os.getenv("ARTIFACT_DIR", str(C.ARTIFACT_DIR)),
    threshold=float(_thr) if _thr else None,
)
app = FastAPI(title="Mini Production Fraud-Scoring API", version=C.MODEL_VERSION)


@app.middleware("http")
async def timing_and_request_id(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:                                   # last-resort guard: no stack traces to clients
        log.exception("unhandled error rid=%s path=%s", rid, request.url.path)
        response = JSONResponse(status_code=500, content={"detail": "internal error", "request_id": rid})
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1e3:.2f}"
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]} for e in exc.errors()]
    service.stats.record(n=1, rejected=1)
    return JSONResponse(status_code=422, content={"detail": errors[:20]})


@app.get("/health", response_model=HealthResponse)
def health():
    return service.health()


@app.get("/metrics")
def metrics():
    return service.stats.snapshot()


def _to_response(result: dict, latency_ms: float) -> PredictionResponse:
    return PredictionResponse(
        transaction_id=result["transaction_id"], fraud_score=result["fraud_score"], decision=result["decision"],
        threshold=result["threshold"], model_version=result["model_version"],
        fallback_used=result["fallback_used"], fallback_reason=result.get("fallback_reason"),
        latency_ms=round(latency_ms, 3),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(req: TransactionRequest):
    t0 = time.perf_counter()
    result = service.predict_records([req.model_dump()])[0]
    if result["status"] == "rejected":                  # defence in depth (e.g. bad timestamp parse)
        return JSONResponse(status_code=422, content={"detail": [{"field": "payload", "message": result["error"]}]})
    return _to_response(result, (time.perf_counter() - t0) * 1e3)


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    t0 = time.perf_counter()
    results = service.predict_records([r.model_dump() for r in req.transactions])
    bad = [i for i, r in enumerate(results) if r["status"] == "rejected"]
    if bad:
        return JSONResponse(status_code=422, content={"detail": [
            {"field": f"transactions.{i}", "message": results[i]["error"]} for i in bad[:20]]})
    lat = (time.perf_counter() - t0) * 1e3
    return BatchResponse(count=len(results), predictions=[_to_response(r, lat / len(results)) for r in results],
                         latency_ms=round(lat, 3))
