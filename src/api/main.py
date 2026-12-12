import logging

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("api")

TRACKING_URI = "sqlite:///mlruns/mlflow.db"
MODEL_URI = "models:/modele-qualite-eau@champion"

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

    return {
        "prediction": pred,
        "qualite_conforme_seuil_iqbp": bool(pred == 1),
        "probabilite_classe_1": proba,
    }