import numpy as np
from fastapi.testclient import TestClient

from src.api import main as api_main
from src.api.main import app

client = TestClient(app)

VALID_SAMPLE_PAYLOAD = {
    "NH3_MED_MGL": 0.02,
    "CHLA_MED_UGL": 2.1,
    "CF_MED_UFC": 85.0,
    "MES_MED_MGL": 5.0,
    "NOX_MED_MGL": 0.24,
    "PTOT_MED_MGL": 0.025,
    "NTOT_MED_MGL": 0.48,
    "SUPERF_QC_KM2": 267.5,
    "PC_FORET": 52.6,
    "PC_AGRICOLE": 19.0,
    "PC_ANTHROPIQUE": 2.9,
    "PC_AQUATIQUE": 1.3,
}


class _DummyBinaryModel:
    """Modèle factice déterministe pour tester les deux classes de prédiction."""

    def __init__(self, predicted_class: int) -> None:
        self._predicted_class = predicted_class
        self.feature_names_in_ = np.array(api_main.FEATURE_COLS, dtype=object)

    def predict(self, df):
        return np.array([self._predicted_class] * len(df))

    def predict_proba(self, df):
        p1 = 0.85 if self._predicted_class == 1 else 0.15
        return np.array([[1.0 - p1, p1]] * len(df))


def _parse_class_counts(metrics_text: str) -> tuple[int, int]:
    """Extrait les compteurs de prédictions pour les classes 0 et 1 depuis /metrics."""
    c0, c1 = 0, 0
    for line in metrics_text.splitlines():
        if line.startswith('model_predictions_total{classe="0"}'):
            c0 = int(float(line.split()[-1]))
        elif line.startswith('model_predictions_total{classe="1"}'):
            c1 = int(float(line.split()[-1]))
    return c0, c1


def test_sante_endpoint():
    """Vérifie que l'endpoint de santé répond correctement avec les métadonnées attendues."""
    response = client.get("/sante")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "model_version" in data
    assert "uptime_seconds" in data


def test_metrics_exposes_technical_and_ml_indicators():
    """Vérifie la présence des métriques techniques (CPU, mémoire, P95) et ML dans /metrics."""
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    for expected in [
        "api_requests_total",
        "api_errors_total",
        "api_error_rate",
        "api_latency_avg_ms",
        "api_latency_p95_ms",
        "api_process_memory_mb",
        "api_process_cpu_seconds_total",
        "model_prediction_proba_avg",
        "model_version_info",
    ]:
        assert expected in body


def test_predire_valid_payload_increments_class_counters(monkeypatch):
    """Vérifie qu'une prédiction valide retourne 200 et incrémente model_predictions_total."""
    before_0, before_1 = _parse_class_counts(client.get("/metrics").text)

    monkeypatch.setattr(api_main, "model", _DummyBinaryModel(1))
    resp_1 = client.post("/predire", json=VALID_SAMPLE_PAYLOAD)
    assert resp_1.status_code == 200
    assert "X-Request-ID" in resp_1.headers
    body_1 = resp_1.json()
    assert body_1["prediction"] == 1
    assert body_1["qualite_conforme_seuil_iqbp"] is True

    monkeypatch.setattr(api_main, "model", _DummyBinaryModel(0))
    resp_0 = client.post("/predire", json=VALID_SAMPLE_PAYLOAD)
    assert resp_0.status_code == 200
    body_0 = resp_0.json()
    assert body_0["prediction"] == 0
    assert body_0["qualite_conforme_seuil_iqbp"] is False

    after_0, after_1 = _parse_class_counts(client.get("/metrics").text)
    assert after_1 == before_1 + 1
    assert after_0 == before_0 + 1


import pytest
from mlflow.exceptions import MlflowException


def test_predire_with_champion_model_if_available():
    """Vérifie que le modèle @champion réel prédit sans erreur sur un échantillon valide."""
    try:
        api_main.load_champion_model()
    except MlflowException as exc:
        pytest.skip(f"Modèle @champion indisponible dans cet environnement : {exc}")

    before_0, before_1 = _parse_class_counts(client.get("/metrics").text)
    response = client.post("/predire", json=VALID_SAMPLE_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in (0, 1)
    assert data["model_version"] != "unknown"
    after_0, after_1 = _parse_class_counts(client.get("/metrics").text)
    assert (after_0 + after_1) == (before_0 + before_1 + 1)


def test_predire_without_loaded_model_returns_503(monkeypatch):
    """Vérifie qu'un code 503 est retourné si aucun modèle n'est chargé."""
    monkeypatch.setattr(api_main, "model", None)
    response = client.post("/predire", json=VALID_SAMPLE_PAYLOAD)
    assert response.status_code == 503


def test_predire_invalid_payload_returns_422():
    """Vérifie la validation Pydantic sur des entrées mal formées, négatives ou hors bornes."""
    response = client.post("/predire", json={"NH3_MED_MGL": "valeur_invalide"})
    assert response.status_code == 422

    negative_val = {**VALID_SAMPLE_PAYLOAD, "NH3_MED_MGL": -1.0}
    assert client.post("/predire", json=negative_val).status_code == 422

    out_of_range = {**VALID_SAMPLE_PAYLOAD, "PC_FORET": 150.0}
    assert client.post("/predire", json=out_of_range).status_code == 422


def test_recharger_error_handling(monkeypatch):
    """Simule un échec de chargement du modèle pour tester la gestion d'erreur de /recharger."""

    def _fail_load():
        raise RuntimeError("Erreur simulée lors du chargement du modèle")

    monkeypatch.setattr(api_main, "load_champion_model", _fail_load)
    response = client.post("/recharger")
    assert response.status_code == 500
