import logging
import time

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("api")

TRACKING_URI = "sqlite:///mlruns/mlflow.db"
MODEL_URI = "models:/modele-qualite-eau@champion"



# Compteurs simples pour l'observabilité technique et métier (compatible Grafana/Prometheus)
METRICS_STATE = {
    "requests_total": 0,
    "errors_total": 0,
    "latency_sum_ms": 0.0,
    "predictions_class_0": 0,
    "predictions_class_1": 0,
}

FEATURE_COLS = [
    "NH3_MED_MGL",
    "CHLA_MED_UGL",
    "CF_MED_UFC",
    "MES_MED_MGL",
    "PTOT_MED_MGL",
    "LATITUDE",
    "LONGITUDE",
]

app = FastAPI(title="API Qualite de l'Eau - MLOps", version="1.0.0")
model = None


class WaterSampleInput(BaseModel):
    NH3_MED_MGL: float | None = Field(default=None, ge=0.0, le=50.0)
    CHLA_MED_UGL: float | None = Field(default=None, ge=0.0, le=5000.0)
    CF_MED_UFC: float | None = Field(default=None, ge=0.0, le=1_000_000.0)
    MES_MED_MGL: float | None = Field(default=None, ge=0.0, le=10_000.0)
    PTOT_MED_MGL: float | None = Field(default=None, ge=0.0, le=50.0)
    LATITUDE: float = Field(..., ge=44.0, le=63.0)
    LONGITUDE: float = Field(..., ge=-80.0, le=-56.0)


def load_champion_model():
    global model
    mlflow.set_tracking_uri(TRACKING_URI)
    loaded = mlflow.sklearn.load_model(MODEL_URI)
    model = loaded
    logger.info("Modele charge depuis %s", MODEL_URI)


@app.on_event("startup")
def startup_event():
    try:
        load_champion_model()
    except (MlflowException, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Impossible de charger le modele au demarrage: %s", exc)


@app.get("/sante")
def sante():
    return {
        "status": "ok",
        "model_uri": MODEL_URI,
        "model_loaded": model is not None,
    }


@app.post("/recharger")
def recharger():
    try:
        load_champion_model()
        return {"status": "reloaded", "model_uri": MODEL_URI}
    except (MlflowException, OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predire")
def predire(sample: WaterSampleInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Modele non charge")

    row = {col: getattr(sample, col) for col in FEATURE_COLS}
    df_input = pd.DataFrame([row], columns=FEATURE_COLS)

    pred = int(model.predict(df_input)[0])
    proba = float(model.predict_proba(df_input)[0][1]) if hasattr(model, "predict_proba") else None

    record_prediction_class(pred)
    
    return {
        "prediction": pred,
        "qualite_conforme_seuil_iqbp": bool(pred == 1),
        "probabilite_classe_1": proba,
    }

def record_prediction_class(predicted_class: int) -> None:
    """Met à jour la répartition des classes prédites pour le suivi du modèle."""
    if int(predicted_class) == 1:
        METRICS_STATE["predictions_class_1"] += 1
    else:
        METRICS_STATE["predictions_class_0"] += 1

@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    # Mesure la latence et le statut de chaque requête HTTP
    start = time.perf_counter()
    METRICS_STATE["requests_total"] += 1
    try:
        response = await call_next(request)
        if response.status_code >= 400:
            METRICS_STATE["errors_total"] += 1
        return response
    except Exception:
        METRICS_STATE["errors_total"] += 1
        raise
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        METRICS_STATE["latency_sum_ms"] += elapsed_ms


@app.get("/metrics")
def metrics_endpoint():
    # Expose les métriques au format texte compatible avec Prometheus et Grafana
    req_total = METRICS_STATE["requests_total"]
    avg_latency = (METRICS_STATE["latency_sum_ms"] / req_total) if req_total > 0 else 0.0
    body = (
        f"# HELP api_requests_total Nombre total de requetes HTTP\n"
        f"# TYPE api_requests_total counter\n"
        f"api_requests_total {req_total}\n"
        f"# HELP api_errors_total Nombre total de requetes en erreur\n"
        f"# TYPE api_errors_total counter\n"
        f"api_errors_total {METRICS_STATE['errors_total']}\n"
        f"# HELP api_latency_avg_ms Latence moyenne des requetes en millisecondes\n"
        f"# TYPE api_latency_avg_ms gauge\n"
        f"api_latency_avg_ms {avg_latency:.2f}\n"
        f"# HELP model_predictions_total Repartition des predictions par classe\n"
        f"# TYPE model_predictions_total counter\n"
        f'model_predictions_total{{classe="0"}} {METRICS_STATE["predictions_class_0"]}\n'
        f'model_predictions_total{{classe="1"}} {METRICS_STATE["predictions_class_1"]}\n'
    )
    return Response(content=body, media_type="text/plain; version=0.0.4")