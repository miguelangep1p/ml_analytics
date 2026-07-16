from pathlib import Path
from typing import Any

import joblib

from app.core.exceptions import ServiceError
from app.schemas.model import ModelMetadata


def load_model(metadata: ModelMetadata, artifact_path: Path) -> Any:
    try:
        model = joblib.load(artifact_path)
    except Exception as exc:
        raise ServiceError("MODEL_LOAD_FAILED", "No fue posible cargar el artefacto.", details={"model_key": metadata.model_key}) from exc
    if not callable(getattr(model, "predict_proba", None)):
        raise ServiceError("PREDICT_PROBA_UNAVAILABLE", "El modelo no implementa predict_proba.", details={"model_key": metadata.model_key})
    classes = getattr(model, "classes_", None)
    if classes is None or metadata.positive_class not in list(classes):
        raise ServiceError("POSITIVE_CLASS_NOT_FOUND", "positive_class no existe en classes_.", details={"model_key": metadata.model_key})
    return model
