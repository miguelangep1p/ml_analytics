import json
from pathlib import Path

import joblib
import numpy as np

from app.schemas.prediction import PredictionFeatures, PredictionRequest
from app.services.model_registry import ModelRegistry
from app.services.prediction_service import PredictionService


FEATURE_ORDER = [
    "days_since_last_activity", "days_since_last_purchase", "never_purchased", "views_last_30_days",
    "carts_last_30_days", "previous_purchases", "sessions_last_30_days",
]


class DeterministicEstimator:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        probability = min(float(values[0][0]) / 10, 1.0)
        return np.asarray([[1 - probability, probability]])


def write_model(root: Path, *, threshold: float = 0.35, include_artifact: bool = True) -> None:
    directory = root / "model_v1"
    directory.mkdir()
    metadata = {
        "model_key": "model_v1", "model_name": "Modelo de prueba", "algorithm": "test", "version": "1.0.0",
        "artifact": "model.joblib", "feature_order": FEATURE_ORDER, "threshold": threshold,
        "positive_class": 1, "no_purchase_recency_value": 67,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if include_artifact:
        joblib.dump(DeterministicEstimator(), directory / "model.joblib")


def request(days: int) -> PredictionRequest:
    return PredictionRequest(model_key="model_v1", features=PredictionFeatures(
        days_since_last_activity=days, days_since_last_purchase=15, never_purchased=False,
        views_last_30_days=17, carts_last_30_days=3, previous_purchases=4, sessions_last_30_days=8,
    ))


def test_loads_valid_metadata_and_applies_threshold(tmp_path: Path) -> None:
    write_model(tmp_path, threshold=0.35)
    registry = ModelRegistry(tmp_path)
    assert len(registry.reload()) == 1
    low = PredictionService(registry).predict(request(2))
    high = PredictionService(registry).predict(request(8))
    assert low.probability == 0.2 and low.predicted_class == 0
    assert high.probability == 0.8 and high.predicted_class == 1


def test_rejects_directory_with_missing_artifact(tmp_path: Path) -> None:
    write_model(tmp_path, include_artifact=False)
    registry = ModelRegistry(tmp_path)
    assert registry.reload() == []
    assert registry.rejected_count == 1


def test_feature_schema_rejects_extra_fields() -> None:
    payload = PredictionFeatures.model_validate
    try:
        payload({"days_since_last_activity": 1, "days_since_last_purchase": 1, "never_purchased": True,
                 "views_last_30_days": 1, "carts_last_30_days": 1, "previous_purchases": 0,
                 "sessions_last_30_days": 1, "unexpected": 2})
        raise AssertionError("extra field accepted")
    except Exception as exc:
        assert "unexpected" in str(exc)
