from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_prediction_service
from app.schemas.model import ErrorResponse
from app.schemas.prediction import BatchPredictionRequest, BatchPredictionResponse, PredictionRequest, PredictionResponse
from app.services.prediction_service import PredictionService

router = APIRouter(prefix="/predictions", tags=["Predictions"])
ERRORS = {
    422: {"model": ErrorResponse, "description": "Variables inválidas."},
    500: {"model": ErrorResponse, "description": "Error durante la inferencia."},
    502: {"model": ErrorResponse, "description": "Salida inválida del modelo."},
    503: {"model": ErrorResponse, "description": "Modelo no disponible."},
}


@router.post("", response_model=PredictionResponse, responses=ERRORS, summary="Ejecutar predicción individual", description="Ordena las siete variables según feature_order y aplica el threshold del metadata.")
def predict(request: PredictionRequest, service: Annotated[PredictionService, Depends(get_prediction_service)]) -> PredictionResponse:
    return service.predict(request)


@router.post("/batch", response_model=BatchPredictionResponse, responses=ERRORS, summary="Ejecutar predicciones masivas", description="Procesa hasta cien entradas y devuelve un resultado por entrada.")
def predict_batch(request: BatchPredictionRequest, service: Annotated[PredictionService, Depends(get_prediction_service)]) -> BatchPredictionResponse:
    return BatchPredictionResponse(predictions=[service.predict(item) for item in request.predictions])
