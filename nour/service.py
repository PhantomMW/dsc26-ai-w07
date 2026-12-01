"""The shortage-risk service: validated requests, guarded prediction, health and metrics.

You write this file.
"""
from __future__ import annotations

import math
import time
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import numpy as np
from pydantic import BaseModel, Field

from nour.fallback import rule_based_risk
from nour.guards import redact

_FEATURE_ORDER = (
    "weeks_of_cover",
    "supplier_lead_time_days",
    "orders_last_4w",
    "supplier_fill_rate",
)


class PredictRequest(BaseModel):
    """Validated shortage prediction request payload."""

    model_config = {"extra": "forbid"}

    branch_id: str = Field(pattern=r"^BR-[0-9]{3}$")
    item_code: str = Field(pattern=r"^[A-Z]{2}-[0-9]{5}$")
    weeks_of_cover: float = Field(ge=0.0, le=52.0, allow_inf_nan=False)
    supplier_lead_time_days: int = Field(ge=0, le=180)
    orders_last_4w: int = Field(ge=0)
    supplier_fill_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    pharmacist_note: str = Field(default="", max_length=500)


class PredictResponse(BaseModel):
    """Shortage prediction response payload."""

    risk: float
    band: Literal["low", "medium", "high"]
    source: Literal["model", "fallback"]
    note_redacted: str
    model_version: str


def band_for(risk: float) -> str:
    """Below 0.3 -> "low"; below 0.7 -> "medium"; otherwise "high" (so 0.3 is medium, 0.7 is high)."""
    if risk < 0.3:
        return "low"
    if risk < 0.7:
        return "medium"
    return "high"


class ShortageService:
    """Guarded shortage prediction service with PII redaction, fallback, and metrics."""

    def __init__(
        self,
        model,
        model_version: str,
        training_ranges: dict[str, tuple[float, float]],
    ):
        self.model = model
        self.model_version = model_version
        self.training_ranges = dict(training_ranges)
        self.log: list[dict] = []

    def _fallback_risk(self, req: PredictRequest) -> float:
        return float(
            rule_based_risk(
                req.weeks_of_cover,
                req.supplier_fill_rate,
                req.supplier_lead_time_days,
            )
        )

    def _is_out_of_range(self, req: PredictRequest) -> bool:
        for feature_name, (lo, hi) in self.training_ranges.items():
            value = getattr(req, feature_name)
            if value < lo or value > hi:
                return True
        return False

    def _predict_with_model(self, req: PredictRequest) -> tuple[float, str, str | None]:
        if self._is_out_of_range(req):
            return self._fallback_risk(req), "fallback", "out_of_range"

        features = np.array(
            [[float(getattr(req, name)) for name in _FEATURE_ORDER]],
            dtype=float,
        )
        try:
            proba = self.model.predict_proba(features)
        except Exception:
            return self._fallback_risk(req), "fallback", "model_error"

        try:
            raw_risk = float(np.asarray(proba)[0, 1])
        except Exception:
            raw_risk = float("nan")

        if not math.isfinite(raw_risk) or raw_risk < 0.0 or raw_risk > 1.0:
            return self._fallback_risk(req), "fallback", "invalid_output"

        return raw_risk, "model", None

    def predict(self, req: PredictRequest) -> PredictResponse:
        """Predict shortage risk with range guards, model error fallbacks, and PII redaction."""
        start = time.perf_counter()
        note_redacted, _ = redact(req.pharmacist_note)
        risk, source, reason = self._predict_with_model(req)
        band = band_for(risk)
        latency_ms = (time.perf_counter() - start) * 1000.0

        self.log.append(
            {
                "branch_id": req.branch_id,
                "item_code": req.item_code,
                "risk": risk,
                "band": band,
                "source": source,
                "reason": reason,
                "note": note_redacted,
                "latency_ms": latency_ms,
            }
        )
        return PredictResponse(
            risk=risk,
            band=band,
            source=source,
            note_redacted=note_redacted,
            model_version=self.model_version,
        )

    def metrics(self) -> dict:
        """{"requests", "fallbacks", "fallback_rate", "p95_latency_ms"} computed from self.log."""
        requests = len(self.log)
        if requests == 0:
            return {
                "requests": 0,
                "fallbacks": 0,
                "fallback_rate": 0.0,
                "p95_latency_ms": 0.0,
            }

        fallbacks = sum(1 for entry in self.log if entry["source"] == "fallback")
        latencies = [entry["latency_ms"] for entry in self.log]
        return {
            "requests": requests,
            "fallbacks": fallbacks,
            "fallback_rate": float(fallbacks / requests),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
        }


def create_app(service: ShortageService) -> FastAPI:
    """Create the FastAPI application exposing /predict, /health, and /metrics."""
    app = FastAPI(title="Nour Pharmacy Shortage Risk Service")

    @app.exception_handler(Exception)
    def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.post("/predict", response_model=PredictResponse)
    def predict_endpoint(req: PredictRequest) -> PredictResponse:
        return service.predict(req)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": service.model_version}

    @app.get("/metrics")
    def metrics() -> dict:
        return service.metrics()

    return app
