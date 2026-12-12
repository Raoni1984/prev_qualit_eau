import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ingestion")

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/raw_clean.csv")


def run_ingestion() -> Path:
    # rglob("*.csv") busca na raiz de data/raw/ E em subpastas como IQBP_csv/
    csv_files = sorted(RAW_DIR.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Aucun fichier CSV trouvé dans {RAW_DIR}.")

    frames = []
    for src_file in csv_files:
        logger.info("Lecture du fichier : %s", src_file)
        df_part = pd.read_csv(src_file, low_memory=False)
        df_part["_source_file"] = str(src_file.relative_to(RAW_DIR))
        logger.info("  -> %d lignes, %d colonnes", len(df_part), len(df_part.columns))
        frames.append(df_part)

    # Concatena todos os CSVs encontrados (mantém colunas diferentes com NaN)
    df_all = pd.concat(frames, ignore_index=True)
    logger.info("Total combiné : %d lignes | %d colonnes", len(df_all), len(df_all.columns))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(OUT_PATH, index=False)
    logger.info("Données enregistrées vers : %s", OUT_PATH)
    return OUT_PATH


if __name__ == "__main__":
    run_ingestion()