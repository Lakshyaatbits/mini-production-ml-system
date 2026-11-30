"""Pydantic (v2) request/response contracts for the REST API."""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .. import config as C

B = C.FIELD_BOUNDS
VB = B["v1"]
EXAMPLE = {"transaction_id": "TXN-DEMO-001", "time_seconds": 142840.0, "amount": 144.8, "v1": -3.6139, "v2": -0.9221, "v3": -4.7499, "v4": 3.373, "v5": -0.5452, "v6": -1.1713, "v7": -4.1723, "v8": 1.517, "v9": -1.7758, "v10": -3.7541, "v11": 2.7316, "v12": -3.4894, "v13": 1.5474, "v14": -4.5713, "v15": -0.518, "v16": -4.2391, "v17": -9.2506, "v18": -2.4348, "v19": 1.9874, "v20": -0.3205, "v21": 0.7868, "v22": 0.8931, "v23": 1.0349, "v24": 0.0977, "v25": -1.3456, "v26": -0.7883, "v27": 1.0554, "v28": 0.1}


class TransactionRequest(BaseModel):
    """One card transaction to score.  Unknown fields are rejected (strict contract).

    `time_seconds` is the seconds-since-stream-start counter of the source data; v1..v28 are the
    anonymised PCA components supplied by the upstream feature pipeline (optional: median-imputed if absent).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, json_schema_extra={"example": EXAMPLE})

    transaction_id: str = Field(..., min_length=1, max_length=C.MAX_STR_LEN)
    time_seconds: float = Field(..., ge=B["time_seconds"][0], le=B["time_seconds"][1], allow_inf_nan=False)
    amount: float = Field(..., ge=B["amount"][0], le=B["amount"][1], allow_inf_nan=False)
    v1: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v2: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v3: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v4: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v5: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v6: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v7: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v8: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v9: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v10: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v11: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v12: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v13: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v14: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v15: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v16: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v17: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v18: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v19: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v20: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v21: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v22: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v23: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v24: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v25: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v26: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v27: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)
    v28: Optional[float] = Field(None, ge=VB[0], le=VB[1], allow_inf_nan=False)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_score: float = Field(..., ge=0.0, le=1.0)
    decision: Literal["review", "approve"]
    threshold: float
    model_version: str
    fallback_used: bool
    fallback_reason: Optional[str] = None
    latency_ms: float


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: List[TransactionRequest] = Field(..., min_length=1, max_length=C.MAX_API_BATCH)


class BatchResponse(BaseModel):
    count: int
    predictions: List[PredictionResponse]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    threshold: Optional[float] = None
    fallback_available: bool
    detail: Optional[str] = None
