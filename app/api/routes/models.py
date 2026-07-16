from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_registry
from app.schemas.model import PublicModelMetadata
from app.services.model_registry import ModelRegistry

router = APIRouter(prefix="/models", tags=["Models"])


@router.get("", response_model=list[PublicModelMetadata], summary="Listar modelos disponibles", description="Devuelve únicamente modelos cuyos metadatos y artefactos fueron validados.")
def list_models(registry: Annotated[ModelRegistry, Depends(get_registry)]) -> list[PublicModelMetadata]:
    return registry.list_models()


@router.post("/reload", response_model=list[PublicModelMetadata], summary="Recargar modelos", description="Escanea model_artifacts sin reiniciar el proceso.")
def reload_models(registry: Annotated[ModelRegistry, Depends(get_registry)]) -> list[PublicModelMetadata]:
    return registry.reload()
