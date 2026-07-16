from typing import Any


class ServiceError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400, details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details if details is not None else {}


class ModelNotLoadedError(ServiceError):
    def __init__(self, model_key: str) -> None:
        super().__init__(
            "MODEL_NOT_LOADED",
            "El modelo solicitado no se encuentra disponible.",
            503,
            {"model_key": model_key},
        )
