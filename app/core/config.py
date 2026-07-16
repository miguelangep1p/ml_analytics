from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]
MODEL_ARTIFACTS_DIR = (APP_ROOT / "model_artifacts").resolve()
API_PREFIX = "/api/v1"
APP_TITLE = "Servicio de Inferencia de Compra"
APP_DESCRIPTION = "Carga modelos previamente entrenados y ejecuta inferencias de compra a 30 dias. No entrena ni modifica modelos."
APP_VERSION = "1.0.0"
