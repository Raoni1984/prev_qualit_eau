from collections import deque
from contextlib import asynccontextmanager
import ctypes
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time
import uuid

from fastapi import FastAPI, HTTPException, Request, Response
import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.config import ALL_MODEL_FEATURES
from src.features.build_features import engineer_features
from src.logging_utils import get_json_logger

LOG_FILE = Path("logs/api_events.jsonl")
PREDICTIONS_LOG_FILE = Path("logs/predictions.jsonl")
logger = get_json_logger("api", log_file=LOG_FILE)

TRACKING_URI = "sqlite:///mlruns/mlflow.db"
MODEL_NAME = "modele-qualite-eau"
MODEL_ALIAS = "champion"
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

START_TIME_MONOTONIC = time.monotonic()

# Compteurs en mémoire exposés sur /metrics au format Prometheus
METRICS_STATE: dict = {
    "requests_total": 0,
    "errors_total": 0,
    "latency_sum_ms": 0.0,
    "latency_max_ms": 0.0,
    "latency_window_ms": deque(maxlen=500),
    "predictions_class_0": 0,
    "predictions_class_1": 0,
    "proba_sum": 0.0,
}

MODEL_META = {
    "version": "unknown",
    "run_id": "unknown",
}

FEATURE_COLS = list(ALL_MODEL_FEATURES)
model = None


class WaterSampleInput(BaseModel):
    """Schéma d'entrée validé par Pydantic aligné sur les 12 variables brutes du modèle."""

    NH3_MED_MGL: float = Field(..., ge=0.0, le=100.0, description="Azote ammoniacal médian (mg/L)")
    CHLA_MED_UGL: float = Field(..., ge=0.0, le=5000.0, description="Chlorophylle a médiane (µg/L)")
    CF_MED_UFC: float = Field(..., ge=0.0, le=1_000_000.0, description="Coliformes fécaux médians (UFC/100 mL)")
    MES_MED_MGL: float = Field(..., ge=0.0, le=100_000.0, description="Matières en suspension médianes (mg/L)")
    NOX_MED_MGL: float = Field(..., ge=0.0, le=500.0, description="Nitrites-nitrates médians (mg/L)")
    PTOT_MED_MGL: float = Field(..., ge=0.0, le=500.0, description="Phosphore total médian (mg/L)")
    NTOT_MED_MGL: float = Field(..., ge=0.0, le=1000.0, description="Azote total médian (mg/L)")
    SUPERF_QC_KM2: float = Field(..., ge=0.0, le=1_000_000.0, description="Superficie du bassin au Québec (km²)")
    PC_FORET: float = Field(..., ge=0.0, le=100.0, description="Pourcentage de couvert forestier (%)")
    PC_AGRICOLE: float = Field(..., ge=0.0, le=100.0, description="Pourcentage de terres agricoles (%)")
    PC_ANTHROPIQUE: float = Field(..., ge=0.0, le=100.0, description="Pourcentage de milieu anthropique (%)")
    PC_AQUATIQUE: float = Field(..., ge=0.0, le=100.0, description="Pourcentage de milieu aquatique (%)")


def _get_process_memory_mb() -> float:
    """Mesure l'empreinte mémoire RSS du processus en Mo (Linux /proc et Windows API)."""
    statm = Path("/proc/self/statm")
    if statm.exists():
        try:
            rss_pages = int(statm.read_text(encoding="utf-8").split()[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round(rss_pages * page_size / (1024.0 * 1024.0), 2)
        except (OSError, ValueError, IndexError):
            return 0.0

    if os.name == "nt":
        try:
            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
        except (AttributeError, OSError):
            return 0.0
    return 0.0


def load_champion_model() -> None:
    """Charge depuis MLflow la version associée à l'alias @champion et ses métadonnées."""
    global model
    mlflow.set_tracking_uri(TRACKING_URI)
    loaded = mlflow.sklearn.load_model(MODEL_URI)
    model = loaded

    try:
        client = mlflow.MlflowClient(tracking_uri=TRACKING_URI)
        mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        MODEL_META["version"] = str(mv.version)
        MODEL_META["run_id"] = str(mv.run_id)
    except MlflowException:
        MODEL_META["version"] = "unknown"
        MODEL_META["run_id"] = "unknown"

    logger.info(
        "Modèle chargé depuis %s (version=%s)",
        MODEL_URI,
        MODEL_META["version"],
        extra={"event": "model_loaded", "context": {"model_uri": MODEL_URI, **MODEL_META}},
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Charge le modèle au démarrage et journalise le cycle de vie du service."""
    logger.info("Démarrage du service API Qualité de l'Eau", extra={"event": "service_start"})
    try:
        load_champion_model()
    except (MlflowException, OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Impossible de charger le modèle au démarrage : %s",
            exc,
            extra={"event": "model_load_failed", "context": {"error": str(exc)}},
        )
    yield
    logger.info("Arrêt du service API Qualité de l'Eau", extra={"event": "service_stop"})


app = FastAPI(
    title="API Qualite de l'Eau - MLOps",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/sante")
def sante():
    """Retourne l'état de santé du service, sa disponibilité et la version du modèle chargé."""
    return {
        "status": "ok",
        "model_uri": MODEL_URI,
        "model_loaded": model is not None,
        "model_version": MODEL_META["version"],
        "model_run_id": MODEL_META["run_id"],
        "uptime_seconds": round(time.monotonic() - START_TIME_MONOTONIC, 2),
    }


@app.post("/recharger")
def recharger():
    """Recharge dynamiquement le modèle @champion depuis le registre MLflow."""
    try:
        load_champion_model()
        return {
            "status": "reloaded",
            "model_uri": MODEL_URI,
            "model_version": MODEL_META["version"],
        }
    except (MlflowException, OSError, RuntimeError, ValueError) as exc:
        logger.error(
            "Échec du rechargement du modèle : %s",
            exc,
            extra={"event": "model_reload_error", "context": {"error": str(exc)}},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def record_prediction_class(predicted_class: int, proba: float | None = None) -> None:
    """Met à jour la répartition des classes prédites et la somme des probabilités."""
    if int(predicted_class) == 1:
        METRICS_STATE["predictions_class_1"] += 1
    else:
        METRICS_STATE["predictions_class_0"] += 1
    if proba is not None:
        METRICS_STATE["proba_sum"] += float(proba)


def _append_prediction_log(payload: dict, pred: int, proba: float | None, request_id: str) -> None:
    """Enregistre l'événement d'inférence au format JSONL pour la traçabilité et le suivi de dérive."""
    try:
        PREDICTIONS_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "request_id": request_id,
            "model_version": MODEL_META["version"],
            "prediction": pred,
            "probabilite_classe_1": proba,
            "features": payload,
        }
        with PREDICTIONS_LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("Impossible d'écrire dans %s : %s", PREDICTIONS_LOG_FILE, exc)


@app.post("/predire")
def predire(sample: WaterSampleInput, request: Request):
    """Exécute le Feature Engineering et l'inférence sur un échantillon validé."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modele non charge")

    raw_dict = sample.model_dump()
    df_features = engineer_features(pd.DataFrame([raw_dict]))
    expected_cols = list(getattr(model, "feature_names_in_", FEATURE_COLS))
    df_input = df_features[[c for c in expected_cols if c in df_features.columns]]

    pred = int(model.predict(df_input)[0])
    proba = float(model.predict_proba(df_input)[0][1]) if hasattr(model, "predict_proba") else None

    record_prediction_class(pred, proba)
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    _append_prediction_log(raw_dict, pred, proba, request_id)

    logger.info(
        "Prédiction exécutée",
        extra={
            "event": "prediction",
            "context": {
                "request_id": request_id,
                "prediction": pred,
                "probabilite_classe_1": round(proba, 4) if proba is not None else None,
                "model_version": MODEL_META["version"],
            },
        },
    )

    return {
        "prediction": pred,
        "qualite_conforme_seuil_iqbp": bool(pred == 1),
        "probabilite_classe_1": proba,
        "model_version": MODEL_META["version"],
        "request_id": request_id,
    }


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """Mesure latence, requêtes, erreurs HTTP et ajoute un identifiant de corrélation X-Request-ID."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    METRICS_STATE["requests_total"] += 1
    completed = False
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        completed = True
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        METRICS_STATE["latency_sum_ms"] += elapsed_ms
        METRICS_STATE["latency_max_ms"] = max(METRICS_STATE["latency_max_ms"], elapsed_ms)
        METRICS_STATE["latency_window_ms"].append(elapsed_ms)

        if not completed or status_code >= 400:
            METRICS_STATE["errors_total"] += 1
            logger.warning(
                "Requête HTTP en erreur",
                extra={
                    "event": "http_error",
                    "context": {
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": status_code,
                        "latency_ms": round(elapsed_ms, 2),
                    },
                },
            )


@app.get("/metrics")
def metrics_endpoint():
    """Expose les métriques techniques et ML au format Prometheus."""
    req_total = METRICS_STATE["requests_total"]
    err_total = METRICS_STATE["errors_total"]
    err_rate = (err_total / req_total) if req_total > 0 else 0.0
    avg_latency = (METRICS_STATE["latency_sum_ms"] / req_total) if req_total > 0 else 0.0
    lat_window = list(METRICS_STATE["latency_window_ms"])
    p95_latency = float(np.percentile(lat_window, 95)) if lat_window else 0.0
    max_latency = METRICS_STATE["latency_max_ms"]
    uptime_s = time.monotonic() - START_TIME_MONOTONIC
    mem_mb = _get_process_memory_mb()
    cpu_s = time.process_time()
    pred_0 = METRICS_STATE["predictions_class_0"]
    pred_1 = METRICS_STATE["predictions_class_1"]
    pred_total = pred_0 + pred_1
    avg_proba = (METRICS_STATE["proba_sum"] / pred_total) if pred_total > 0 else 0.0
    model_loaded_val = 1 if model is not None else 0

    body = (
        f"# HELP api_requests_total Nombre total de requetes HTTP\n"
        f"# TYPE api_requests_total counter\n"
        f"api_requests_total {req_total}\n"
        f"# HELP api_errors_total Nombre total de requetes en erreur\n"
        f"# TYPE api_errors_total counter\n"
        f"api_errors_total {err_total}\n"
        f"# HELP api_error_rate Ratio d'erreurs HTTP sur les requetes totales\n"
        f"# TYPE api_error_rate gauge\n"
        f"api_error_rate {err_rate:.4f}\n"
        f"# HELP api_latency_avg_ms Latence moyenne des requetes en millisecondes\n"
        f"# TYPE api_latency_avg_ms gauge\n"
        f"api_latency_avg_ms {avg_latency:.2f}\n"
        f"# HELP api_latency_p95_ms Latence P95 des requetes en millisecondes\n"
        f"# TYPE api_latency_p95_ms gauge\n"
        f"api_latency_p95_ms {p95_latency:.2f}\n"
        f"# HELP api_latency_max_ms Latence maximale des requetes en millisecondes\n"
        f"# TYPE api_latency_max_ms gauge\n"
        f"api_latency_max_ms {max_latency:.2f}\n"
        f"# HELP api_uptime_seconds Duree de fonctionnement du service en secondes\n"
        f"# TYPE api_uptime_seconds gauge\n"
        f"api_uptime_seconds {uptime_s:.2f}\n"
        f"# HELP api_model_loaded Disponibilite du modele en memoire (1=oui, 0=non)\n"
        f"# TYPE api_model_loaded gauge\n"
        f"api_model_loaded {model_loaded_val}\n"
        f"# HELP api_process_memory_mb Memoire RSS du processus en Mo\n"
        f"# TYPE api_process_memory_mb gauge\n"
        f"api_process_memory_mb {mem_mb:.2f}\n"
        f"# HELP api_process_cpu_seconds_total Temps CPU processus cumule en secondes\n"
        f"# TYPE api_process_cpu_seconds_total counter\n"
        f"api_process_cpu_seconds_total {cpu_s:.4f}\n"
        f"# HELP model_predictions_total Repartition des predictions par classe\n"
        f"# TYPE model_predictions_total counter\n"
        f'model_predictions_total{{classe="0"}} {pred_0}\n'
        f'model_predictions_total{{classe="1"}} {pred_1}\n'
        f"# HELP model_prediction_proba_avg Probabilite moyenne predite pour la classe 1\n"
        f"# TYPE model_prediction_proba_avg gauge\n"
        f"model_prediction_proba_avg {avg_proba:.4f}\n"
        f"# HELP model_version_info Metadonnees de la version @champion active\n"
        f"# TYPE model_version_info gauge\n"
        f'model_version_info{{model_name="{MODEL_NAME}",alias="{MODEL_ALIAS}",version="{MODEL_META["version"]}"}} 1\n'
    )
    return Response(content=body, media_type="text/plain; version=0.0.4")
