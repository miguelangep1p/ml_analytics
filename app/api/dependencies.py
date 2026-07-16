from fastapi import Request

from app.services.model_registry import ModelRegistry
from app.services.prediction_service import PredictionService


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service
