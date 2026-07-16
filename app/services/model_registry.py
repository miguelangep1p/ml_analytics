import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

from app.core.exceptions import ModelNotLoadedError, ServiceError
from app.schemas.model import ModelMetadata, PublicModelMetadata
from app.services.metadata_validator import load_and_validate_metadata
from app.services.model_loader import load_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedModel:
    metadata: ModelMetadata
    model: Any
    loaded_at: datetime


class ModelRegistry:
    def __init__(self, artifacts_dir: Path) -> None:
        self._artifacts_dir = artifacts_dir.resolve()
        self._models: dict[str, LoadedModel] = {}
        self._rejected: list[dict[str, str]] = []
        self._lock = RLock()

    def reload(self) -> list[PublicModelMetadata]:
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)
        loaded: dict[str, LoadedModel] = {}
        rejected: list[dict[str, str]] = []
        for model_dir in sorted(path for path in self._artifacts_dir.iterdir() if path.is_dir()):
            try:
                metadata, artifact_path = load_and_validate_metadata(model_dir, self._artifacts_dir)
                if metadata.model_key in loaded:
                    raise ServiceError("DUPLICATE_MODEL_KEY", "model_key debe ser unico.", details={"model_key": metadata.model_key})
                loaded[metadata.model_key] = LoadedModel(metadata, load_model(metadata, artifact_path), datetime.now(timezone.utc))
            except ServiceError as exc:
                rejected.append({"directory": model_dir.name, "code": exc.code})
                logger.warning("Modelo rechazado: directory=%s code=%s", model_dir.name, exc.code)
        with self._lock:
            self._models = loaded
            self._rejected = rejected
        return self.list_models()

    def list_models(self) -> list[PublicModelMetadata]:
        with self._lock:
            return [self._public(item) for item in self._models.values()]

    def get(self, model_key: str) -> LoadedModel:
        with self._lock:
            model = self._models.get(model_key)
        if model is None:
            raise ModelNotLoadedError(model_key)
        return model

    @property
    def rejected_count(self) -> int:
        with self._lock:
            return len(self._rejected)

    @staticmethod
    def _public(item: LoadedModel) -> PublicModelMetadata:
        return PublicModelMetadata(**item.metadata.model_dump(exclude={"artifact"}), loaded_at=item.loaded_at)
