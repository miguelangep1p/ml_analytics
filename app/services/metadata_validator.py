import json
from pathlib import Path

from pydantic import ValidationError

from app.core.exceptions import ServiceError
from app.schemas.model import ModelMetadata


def load_and_validate_metadata(model_dir: Path, artifacts_root: Path) -> tuple[ModelMetadata, Path]:
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.is_file():
        raise ServiceError("METADATA_NOT_FOUND", "No se encontro metadata.json.", details={"directory": model_dir.name})
    try:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata = ModelMetadata.model_validate(raw)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ServiceError("INVALID_METADATA", "metadata.json no es valido.", details={"directory": model_dir.name, "reason": str(exc)}) from exc

    artifact_path = (model_dir / metadata.artifact).resolve()
    resolved_root = artifacts_root.resolve()
    if artifact_path.parent != model_dir.resolve() or resolved_root not in artifact_path.parents:
        raise ServiceError("INVALID_ARTIFACT_PATH", "La ruta del artefacto no es valida.", details={"model_key": metadata.model_key})
    if not artifact_path.is_file():
        raise ServiceError("ARTIFACT_NOT_FOUND", "El artefacto indicado no existe.", details={"model_key": metadata.model_key})
    return metadata, artifact_path
