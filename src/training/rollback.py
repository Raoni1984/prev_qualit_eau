import argparse
import logging
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import mlflow

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("rollback")

TRACKING_URI = "sqlite:///mlruns/mlflow.db"
MODEL_NAME = "modele-qualite-eau"


def list_model_versions(tracking_uri: str = TRACKING_URI) -> list[dict]:
    """Liste les versions enregistrées dans MLflow et leurs alias actifs."""
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    rm = client.get_registered_model(MODEL_NAME)
    aliases_by_ver: dict[str, list[str]] = {}
    for alias, ver in (rm.aliases or {}).items():
        aliases_by_ver.setdefault(str(ver), []).append(alias)

    rows = []
    for mv in sorted(versions, key=lambda x: int(x.version)):
        run = client.get_run(mv.run_id)
        rows.append({
            "version": int(mv.version),
            "run_name": run.info.run_name,
            "f1": round(float(run.data.metrics.get("f1", 0.0)), 4),
            "roc_auc": round(float(run.data.metrics.get("roc_auc", 0.0)), 4),
            "aliases": aliases_by_ver.get(str(mv.version), []),
        })
    return rows


def rollback_champion(
    target_version: str | None = None,
    target_alias: str = "challenger",
    reload_api_url: str | None = "http://127.0.0.1:8000/recharger",
    tracking_uri: str = TRACKING_URI,
) -> dict:
    """Réattribue l'alias @champion vers une version antérieure et recharge l'API si active."""
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    rm = client.get_registered_model(MODEL_NAME)
    aliases = rm.aliases or {}
    previous_champion = aliases.get("champion")

    if target_version is None:
        if target_alias not in aliases:
            raise ValueError(f"Aucun alias '@{target_alias}' défini pour le rollback.")
        target_version = str(aliases[target_alias])

    client.set_registered_model_alias(MODEL_NAME, "champion", str(target_version))
    if previous_champion and str(previous_champion) != str(target_version):
        client.set_registered_model_alias(MODEL_NAME, "previous_champion", str(previous_champion))

    api_reloaded = False
    api_status = "API non contactée"
    if reload_api_url:
        try:
            req = Request(reload_api_url, data=b"{}", method="POST")
            opener = build_opener(ProxyHandler({}))
            with opener.open(req, timeout=3.0) as resp:
                api_reloaded = resp.status == 200
                api_status = f"HTTP {resp.status}"
        except (URLError, TimeoutError, OSError) as exc:
            api_status = f"API hors ligne ({exc})"

    logger.info(
        "Rollback effectué : @champion v%s -> v%s | Rechargement API : %s",
        previous_champion,
        target_version,
        api_status,
    )
    return {
        "previous_champion": previous_champion,
        "new_champion": str(target_version),
        "api_reloaded": api_reloaded,
        "api_status": api_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gestion et rollback du modèle @champion MLflow.")
    parser.add_argument("--list", action="store_true", help="Affiche les versions enregistrées.")
    parser.add_argument("--to-version", type=str, default=None, help="Version cible pour @champion.")
    parser.add_argument("--to-challenger", action="store_true", help="Bascule @champion vers @challenger.")
    parser.add_argument("--no-reload", action="store_true", help="Ne pas appeler POST /recharger.")
    args = parser.parse_args()

    if args.list:
        for row in list_model_versions():
            print(row)
        return

    if args.to_version is None and not args.to_challenger:
        parser.error("Spécifiez --list, --to-version <N> ou --to-challenger.")

    res = rollback_champion(
        target_version=args.to_version,
        target_alias="challenger",
        reload_api_url=None if args.no_reload else "http://127.0.0.1:8000/recharger",
    )
    print(res)


if __name__ == "__main__":
    main()
