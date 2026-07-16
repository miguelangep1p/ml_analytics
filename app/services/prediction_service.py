import numpy as np

from app.core.exceptions import ServiceError
from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.model_registry import ModelRegistry


class PredictionService:
    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        loaded = self._registry.get(request.model_key)
        values = request.features.model_dump()
        ordered = [int(values[name]) if isinstance(values[name], bool) else values[name] for name in loaded.metadata.feature_order]
        try:
            probabilities = loaded.model.predict_proba(np.asarray([ordered], dtype=float))
            classes = list(loaded.model.classes_)
            positive_index = classes.index(loaded.metadata.positive_class)
            probability = float(probabilities[0][positive_index])
        except Exception as exc:
            raise ServiceError("INFERENCE_FAILED", "El modelo no pudo ejecutar la inferencia.", 500, {"model_key": request.model_key}) from exc
        if not np.isfinite(probability) or probability < 0 or probability > 1:
            raise ServiceError("INVALID_MODEL_OUTPUT", "El modelo devolvio una probabilidad invalida.", 502, {"model_key": request.model_key})
        predicted_class = 1 if probability >= loaded.metadata.threshold else 0
        return PredictionResponse(
            model_key=loaded.metadata.model_key,
            model_name=loaded.metadata.model_name,
            algorithm=loaded.metadata.algorithm,
            model_version=loaded.metadata.version,
            probability=probability,
            threshold=loaded.metadata.threshold,
            predicted_class=int(predicted_class),
            positive_class=loaded.metadata.positive_class,
        )
