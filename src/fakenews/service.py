"""HTTP API and web page for the headline model."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram
from prometheus_client import generate_latest as render_metrics
from pydantic import BaseModel, StringConstraints
from pydantic import Field as PydanticField

from . import __version__
from .combined import load_model
from .search import load_search

MAX_CHARS = 500
MAX_BATCH = 100
Headline = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CHARS)
]
NOTICE = (
    "The label is based only on wording. fact_checks lists published fact checks of the same "
    "claim, if one was found. An empty list does not mean the claim is true."
)


class PredictRequest(BaseModel):
    headline: Headline


class BatchRequest(BaseModel):
    headlines: list[Headline] = PydanticField(min_length=1, max_length=MAX_BATCH)


class WordEffect(BaseModel):
    term: str
    effect: float = PydanticField(description="Log-odds. Positive pushes towards fake.")


class FactCheck(BaseModel):
    claim: str
    rating: str = PydanticField(description="In the fact-checker's own words.")
    verdict: str = PydanticField(description="false, misleading, true or other")
    publisher: str
    url: str
    date: str
    same_claim: float = PydanticField(description="Chance that this is the same claim.")


class PredictResponse(BaseModel):
    fact_checks: list[FactCheck]
    label: str
    fake_probability: float
    explanation: list[WordEffect]
    warnings: list[str]
    model_version: str
    notice: str = NOTICE


def create_app(model_dir: Path | str = "models") -> FastAPI:
    registry = CollectorRegistry()
    predictions = Counter(
        "fakenews_predictions_total", "Predictions by label", ["label"], registry=registry
    )
    searches = Counter(
        "fakenews_searches_total", "Fact-check searches", ["found"], registry=registry
    )
    latency = Histogram(
        "fakenews_request_seconds", "Request time", ["path", "status"], registry=registry
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = load_model(Path(model_dir))
        app.state.search = load_search(Path(model_dir))
        yield

    app = FastAPI(title="Fake News Detector", version=__version__, lifespan=lifespan)
    app.state.model = app.state.search = None

    @app.middleware("http")
    async def record_latency(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")  # keeps metric labels bounded
        latency.labels(path, str(response.status_code)).observe(time.perf_counter() - start)
        return response

    def find_fact_checks(text: str) -> list[FactCheck]:
        if app.state.search is None:
            return []
        found = app.state.search(text)
        searches.labels(str(bool(found)).lower()).inc()
        return [FactCheck(**m.__dict__) for m in found]

    def predict_one(text: str) -> PredictResponse:
        model = app.state.model
        if model is None:
            raise HTTPException(503, "Model is not loaded.")
        result = model.predict(text)
        predictions.labels(result.label).inc()
        return PredictResponse(
            fact_checks=find_fact_checks(text),
            label=result.label,
            fake_probability=round(result.fake_probability, 4),
            explanation=[WordEffect(term=t, effect=round(e, 4)) for t, e in result.contributions],
            warnings=result.warnings,
            model_version=model.metadata.get("version", "unknown"),
        )

    @app.post("/v1/predict")
    def predict(body: PredictRequest) -> PredictResponse:
        return predict_one(body.headline)

    @app.post("/v1/predict/batch")
    def predict_batch(body: BatchRequest) -> list[PredictResponse]:
        return [predict_one(h) for h in body.headlines]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(response: Response) -> dict:
        model = app.state.model
        if model is None:
            response.status_code = 503
            return {"status": "loading"}
        return {
            "status": "ready",
            "model": model.metadata,
            "threshold": model.threshold,
            "fact_checks": len(app.state.search.archive) if app.state.search else 0,
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(render_metrics(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> str:
        return files("fakenews").joinpath("web/index.html").read_text(encoding="utf-8")

    return app
