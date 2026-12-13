import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ingestion")

STATIONS_PATH = Path("data/raw/IQBP_csv/stations_p.csv")
DRAINAGE_PATH = Path("data/raw/IQBP_csv/ad_s.csv")
NATIONAL_PATH = Path("data/raw/Water-Qual-Eau-Sites-National.csv")
OUT_PATH = Path("data/processed/raw_clean.csv")
SUMMARY_PATH = Path("reports/ingestion_summary.json")


def load_csv_with_retry(file_path: Path, retries: int = 3, delay_s: float = 0.5) -> pd.DataFrame:
    """Charge un fichier CSV avec tentatives de reprise en cas d'erreur d'E/S transitoire."""
    if not file_path.exists():
        raise FileNotFoundError(f"Fichier source introuvable : {file_path}")

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            df = pd.read_csv(file_path, low_memory=False)
            if df.empty:
                raise ValueError(f"Le fichier CSV est vide : {file_path}")
            logger.info(
                "Fichier chargé (%s) | tentative=%d/%d | lignes=%d | colonnes=%d",
                file_path,
                attempt,
                retries,
                len(df),
                len(df.columns),
            )
            return df
        except (OSError, pd.errors.ParserError, ValueError) as exc:
            last_exc = exc
            logger.warning(
                "Échec lecture %s (tentative %d/%d) : %s", file_path, attempt, retries, exc
            )
            if attempt < retries:
                time.sleep(delay_s)

    raise RuntimeError(f"Impossible de lire {file_path} après {retries} tentatives") from last_exc


def merge_station_and_drainage(
    stations_df: pd.DataFrame,
    drainage_df: pd.DataFrame,
    join_key: str = "NO_BQMA",
) -> pd.DataFrame:
    """Effectue une jointure relationnelle gauche entre stations_p et ad_s sur NO_BQMA."""
    if join_key not in stations_df.columns:
        raise ValueError(f"Clé de jointure '{join_key}' absente de stations_p.")
    if join_key not in drainage_df.columns:
        raise ValueError(f"Clé de jointure '{join_key}' absente de ad_s.")

    drainage_dedup = drainage_df.drop_duplicates(subset=[join_key]).copy()
    merged = stations_df.merge(
        drainage_dedup,
        on=join_key,
        how="left",
        suffixes=("", "_ads"),
    )
    return merged


def run_ingestion(
    stations_path: Path = STATIONS_PATH,
    drainage_path: Path = DRAINAGE_PATH,
    national_path: Path = NATIONAL_PATH,
    out_path: Path = OUT_PATH,
    summary_path: Path = SUMMARY_PATH,
) -> Path:
    """Extrait les données brutes MELCCFP, effectue la jointure NO_BQMA et trace l'extraction."""
    stations_df = load_csv_with_retry(stations_path)
    drainage_df = load_csv_with_retry(drainage_path)

    national_rows = 0
    if national_path.exists():
        national_df = load_csv_with_retry(national_path)
        national_rows = int(len(national_df))

    merged_df = merge_station_and_drainage(stations_df, drainage_df, join_key="NO_BQMA")
    matched_count = int(merged_df["SUPERF_QC_KM2"].notna().sum()) if "SUPERF_QC_KM2" in merged_df.columns else 0
    match_rate = round(matched_count / max(len(merged_df), 1) * 100.0, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(out_path, index=False)

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "sources": {
            "stations_p": {"path": str(stations_path), "rows": int(len(stations_df)), "cols": int(len(stations_df.columns))},
            "ad_s": {"path": str(drainage_path), "rows": int(len(drainage_df)), "cols": int(len(drainage_df.columns))},
            "national_sites_reference": {"path": str(national_path), "rows": national_rows},
        },
        "join": {
            "key": "NO_BQMA",
            "type": "left",
            "merged_rows": int(len(merged_df)),
            "merged_cols": int(len(merged_df.columns)),
            "drainage_matched_rows": matched_count,
            "drainage_match_rate_pct": match_rate,
        },
        "output_path": str(out_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Ingestion terminée : %d lignes × %d colonnes (jointure bassin versant : %.2f%%) -> %s",
        len(merged_df),
        len(merged_df.columns),
        match_rate,
        out_path,
    )
    return out_path


if __name__ == "__main__":
    run_ingestion()
