from fastapi.testclient import TestClient

from src.api import main as api_main
from src.api.main import app

client = TestClient(app)


def test_sante_endpoint():
    # Vérifie que l'endpoint de santé répond correctement
    response = client.get("/sante")
    assert response.status_code == 200


def test_predire_invalid_payload_returns_422():
    # Vérifie la validation Pydantic sur une entrée mal formée
    response = client.post("/predire", json={"NH3_MED_MGL": "valeur_invalide"})
    assert response.status_code == 422


def test_recharger_error_handling(monkeypatch):
    # Simule un échec de chargement du modèle pour tester la gestion d'erreur de /recharger
    def _fail_load():
        raise RuntimeError("Erreur simulée lors du chargement du modèle")

    monkeypatch.setattr(api_main, "load_champion_model", _fail_load)
    response = client.post("/recharger")
    assert response.status_code == 500