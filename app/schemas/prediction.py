from pydantic import BaseModel, ConfigDict, Field


class PredictionFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    days_since_last_activity: int = Field(ge=0)
    days_since_last_purchase: int = Field(ge=0)
    never_purchased: bool
    views_last_30_days: int = Field(ge=0)
    carts_last_30_days: int = Field(ge=0)
    previous_purchases: int = Field(ge=0)
    sessions_last_30_days: int = Field(ge=0)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_key: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    features: PredictionFeatures


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    predictions: list[PredictionRequest] = Field(min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    model_key: str
    model_name: str
    algorithm: str
    model_version: str
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    predicted_class: int
    positive_class: int | str


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
