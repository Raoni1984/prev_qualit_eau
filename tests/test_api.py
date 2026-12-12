from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_sante():
    response = client.get("/sante")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data


def test_predire_valide():
    payload = {
        "NH3_MED_MGL": 0.02,
        "CHLA_MED_UGL": 1.5,
        "CF_MED_UFC": 120.0,
        "MES_MED_MGL": 5.0,
        "PTOT_MED_MGL": 0.02,
        "LATITUDE": 46.8,
        "LONGITUDE": -71.2,
    }
    response = client.post("/predire", json=payload)
    if data_loaded := response.status_code == 200:
        assert data_loaded
        body = response.json()
        assert body["prediction"] in (0, 1)
        assert isinstance(body["qualite_conforme_seuil_iqbp"], bool)
        assert 0.0 <= body["probabilite_classe_1"] <= 1.0
    else:
        assert response.status_code == 503


def test_predire_invalide_latitude():
    payload = {
        "LATITUDE": 10.0,
        "LONGITUDE": -71.2,
    }
    response = client.post("/predire", json=payload)
    assert response.status_code == 422