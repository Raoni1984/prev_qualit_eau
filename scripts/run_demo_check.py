import json
import logging
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import pandas as pd

from src.config import BASE_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("demo_check")

BASE_URL = "http://127.0.0.1:8000"
TEST_CSV = Path("data/processed/test.csv")


def send_json_request(method: str, path: str, payload: dict | None = None) -> tuple[int, str]:
    """Envoie une requête HTTP JSON vers l'API locale et retourne (code_http, corps)."""
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    opener = build_opener(ProxyHandler({}))

    try:
        with opener.open(req, timeout=5.0) as resp:
            return resp.status, resp.read().decode("utf-8")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, body


def build_diverse_payloads(n_per_class: int = 3) -> list[dict]:
    """Sélectionne des échantillons réels de classe 0 (dégradée) et 1 (conforme) depuis test.csv."""
    if TEST_CSV.exists():
        df = pd.read_csv(TEST_CSV)
        feature_cols = [c for c in BASE_FEATURES if c in df.columns]
        if not df.empty and feature_cols and "target" in df.columns:
            payloads: list[dict] = []
            for target_val in (0, 1):
                subset = df[df["target"] == target_val].head(n_per_class)
                for _, row in subset.iterrows():
                    payloads.append({col: float(row[col]) for col in feature_cols})
            if payloads:
                return payloads

    return [
        {
            "NH3_MED_MGL": 0.15,
            "CHLA_MED_UGL": 12.0,
            "CF_MED_UFC": 1200.0,
            "MES_MED_MGL": 25.0,
            "NOX_MED_MGL": 1.8,
            "PTOT_MED_MGL": 0.12,
            "NTOT_MED_MGL": 2.4,
            "SUPERF_QC_KM2": 250.0,
            "PC_FORET": 30.0,
            "PC_AGRICOLE": 45.0,
            "PC_ANTHROPIQUE": 15.0,
            "PC_AQUATIQUE": 2.0,
        },
        {
            "NH3_MED_MGL": 0.01,
            "CHLA_MED_UGL": 1.2,
            "CF_MED_UFC": 20.0,
            "MES_MED_MGL": 2.5,
            "NOX_MED_MGL": 0.12,
            "PTOT_MED_MGL": 0.012,
            "NTOT_MED_MGL": 0.30,
            "SUPERF_QC_KM2": 420.0,
            "PC_FORET": 78.0,
            "PC_AGRICOLE": 5.0,
            "PC_ANTHROPIQUE": 1.0,
            "PC_AQUATIQUE": 4.0,
        },
    ]


def extract_prediction_counts(metrics_text: str) -> tuple[float, float]:
    """Extrait les compteurs model_predictions_total pour les classes 0 et 1."""
    count_0 = 0.0
    count_1 = 0.0
    for line in metrics_text.splitlines():
        if line.startswith('model_predictions_total{classe="0"}'):
            count_0 = float(line.split()[-1])
        elif line.startswith('model_predictions_total{classe="1"}'):
            count_1 = float(line.split()[-1])
    return count_0, count_1


def main() -> None:
    """Vérifie l'API, envoie des échantillons des deux classes, contrôle /metrics, le drift et le HTML."""
    try:
        status_health, body_health = send_json_request("GET", "/sante")
        logger.info("GET /sante -> %s | %s", status_health, body_health)
    except (URLError, TimeoutError, OSError) as exc:
        logger.error(
            "L'API n'est pas accessible sur %s (%s). "
            "Démarrez-la d'abord dans un autre terminal avec : "
            "uvicorn src.api.main:app --host 127.0.0.1 --port 8000",
            BASE_URL,
            exc,
        )
        return

    _, metrics_before = send_json_request("GET", "/metrics")
    before_0, before_1 = extract_prediction_counts(metrics_before)

    for idx, payload in enumerate(build_diverse_payloads(n_per_class=3), start=1):
        status_pred, body_pred = send_json_request("POST", "/predire", payload)
        logger.info("POST /predire #%d -> %s | %s", idx, status_pred, body_pred)
        if status_pred != 200:
            raise RuntimeError(f"Échec de POST /predire : HTTP {status_pred} | {body_pred}")

    # Test contrôlé d'une entrée invalide (422) pour valider la télémétrie d'erreurs
    invalid_status, _ = send_json_request("POST", "/predire", {"NH3_MED_MGL": -5.0})
    logger.info("POST /predire (validation 422 attendue) -> HTTP %s", invalid_status)

    _, metrics_text = send_json_request("GET", "/metrics")
    after_0, after_1 = extract_prediction_counts(metrics_text)
    if after_0 <= before_0 or after_1 <= before_1:
        raise RuntimeError(
            "Les deux compteurs classe 0 et classe 1 doivent progresser avec des échantillons variés."
        )
    logger.info(
        "Compteurs de prédiction mis à jour : classe 0 (%.0f -> %.0f), classe 1 (%.0f -> %.0f)",
        before_0,
        after_0,
        before_1,
        after_1,
    )

    print("\n--- Extrait /metrics ---")
    for line in metrics_text.splitlines():
        if not line.startswith("#") and line.strip():
            print(line)

    logger.info("Exécution de src.monitoring.drift...")
    subprocess.run([sys.executable, "-m", "src.monitoring.drift"], check=True)

    logger.info("Exécution de src.monitoring.dashboard...")
    subprocess.run([sys.executable, "-m", "src.monitoring.dashboard"], check=True)

    logger.info("Terminé ! Ouvrez reports/dashboard.html dans votre navigateur.")


if __name__ == "__main__":
    main()
