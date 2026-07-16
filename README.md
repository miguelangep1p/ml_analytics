# Servicio FastAPI

Servicio exclusivo de inferencia. Inicia sin modelos, mantiene `/health`, devuelve una lista vacía en `/api/v1/models` y responde `MODEL_NOT_LOADED` al predecir sin un artefacto válido.

Cada subdirectorio de `model_artifacts` debe contener `model.joblib` y `metadata.json`. El metadata define las siete variables, su orden, threshold, clase positiva y recencia para clientes sin compras. No se aceptan rutas ni cargas HTTP de artefactos.

Ejecución: `.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000`. Pruebas: `.\.venv\Scripts\python.exe -m pytest`. Documentación: `/docs`, `/redoc` y `/openapi.json`.
