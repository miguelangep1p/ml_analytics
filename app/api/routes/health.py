from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.dependencies import get_registry
from app.services.model_registry import ModelRegistry

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    models_loaded: int
    rejected_models: int


@router.get("/health", response_model=HealthResponse, summary="Verificar el estado del servicio", description="Disponible incluso cuando no existen modelos cargados.")
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadyResponse, summary="Verificar disponibilidad de inferencia", description="Informa cuántos modelos válidos están cargados.")
def ready(registry: Annotated[ModelRegistry, Depends(get_registry)]) -> ReadyResponse:
    count = len(registry.list_models())
    return ReadyResponse(status="ready" if count else "no_models", models_loaded=count, rejected_models=registry.rejected_count)
