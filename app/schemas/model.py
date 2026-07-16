from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


EXPECTED_FEATURES = {
    "days_since_last_activity",
    "days_since_last_purchase",
    "never_purchased",
    "views_last_30_days",
    "carts_last_30_days",
    "previous_purchases",
    "sessions_last_30_days",
}


class ModelMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_key: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    model_name: str = Field(min_length=1)
    algorithm: str = Field(min_length=1)
    version: str = Field(min_length=1)
    artifact: str = Field(min_length=1)
    feature_order: list[str] = Field(min_length=1)
    threshold: float = Field(ge=0, le=1)
    positive_class: int | str
    no_purchase_recency_value: int = Field(ge=0)

    @field_validator("feature_order")
    @classmethod
    def validate_features(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)) or set(value) != EXPECTED_FEATURES:
            raise ValueError("feature_order debe contener exactamente las siete variables soportadas")
        return value

    @field_validator("artifact")
    @classmethod
    def validate_artifact_name(cls, value: str) -> str:
        if value in {".", ".."} or "/" in value or "\\" in value:
            raise ValueError("artifact debe ser un nombre de archivo, no una ruta")
        return value


class PublicModelMetadata(BaseModel):
    model_key: str
    model_name: str
    algorithm: str
    version: str
    feature_order: list[str]
    threshold: float
    positive_class: int | str
    no_purchase_recency_value: int
    loaded_at: datetime


class ModelReloadResponse(BaseModel):
    models: list[PublicModelMetadata]
    rejected: int = Field(ge=0)


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: dict[str, Any] | list[Any]
