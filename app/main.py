from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import health, models, predictions
from app.core.config import API_PREFIX, APP_DESCRIPTION, APP_TITLE, APP_VERSION, MODEL_ARTIFACTS_DIR
from app.core.exceptions import ServiceError
from app.core.logging import configure_logging
from app.services.model_registry import ModelRegistry
from app.services.prediction_service import PredictionService

configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    registry = ModelRegistry(MODEL_ARTIFACTS_DIR)
    registry.reload()
    app.state.registry = registry
    app.state.prediction_service = PredictionService(registry)
    yield


app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
    openapi_tags=[
        {"name": "Health", "description": "Estado del servicio."},
        {"name": "Models", "description": "Modelos entrenados disponibles."},
        {"name": "Predictions", "description": "Inferencias individuales y masivas."},
    ],
)


@app.exception_handler(ServiceError)
async def service_error_handler(_: Request, exc: ServiceError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"code": exc.code, "message": exc.message, "details": exc.details})


app.include_router(health.router)
app.include_router(models.router, prefix=API_PREFIX)
app.include_router(predictions.router, prefix=API_PREFIX)
