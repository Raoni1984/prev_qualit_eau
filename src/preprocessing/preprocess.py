import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("preprocessing")

IN_PATH = Path("data/processed/raw_clean.csv")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")


def impute_with_train_medians(
    train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcule la médiane uniquement sur train_df et l'applique sur train_df et test_df."""
    train_out = train_df.copy()
    test_out = test_df.copy()

    for col in cols:
        mediana = train_out[col].median()
        if pd.isna(mediana):
            mediana = 0.0
        train_out[col] = train_out[col].fillna(mediana)
        test_out[col] = test_out[col].fillna(mediana)

    return train_out, test_out


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Conserve uniquement les colonnes numériques exploitables
    num_df = df.select_dtypes(include=["number"]).copy()
    num_df = num_df.dropna(axis=1, how="all")

    if num_df.shape[1] < 2:
        raise ValueError("Pas assez de colonnes numériques exploitables dans le CSV.")

    num_df = num_df.dropna(thresh=max(1, int(num_df.shape[1] * 0.6)))
    feature_cols = list(num_df.columns[:6])
    work_df = num_df[feature_cols].copy()

    for col in feature_cols:
        work_df[col] = work_df[col].fillna(work_df[col].median())

    # Cible binaire basée sur la médiane de la première variable numérique
    seuil = work_df[feature_cols[0]].median()
    work_df["target"] = (work_df[feature_cols[0]] >= seuil).astype(int)
    return work_df.dropna().reset_index(drop=True)


def run_preprocessing() -> None:
    logger.info("Chargement de %s", IN_PATH)
    df = pd.read_csv(IN_PATH, low_memory=False)

    num_df = df.select_dtypes(include=["number"]).copy().dropna(axis=1, how="all")
    if num_df.shape[1] < 2:
        raise ValueError("Pas assez de colonnes numériques exploitables dans le CSV.")

    num_df = num_df.dropna(thresh=max(1, int(num_df.shape[1] * 0.6)))
    feature_cols = list(num_df.columns[:6])
    work_df = num_df[feature_cols].copy()

    seuil = work_df[feature_cols[0]].median()
    work_df["target"] = (work_df[feature_cols[0]] >= seuil).astype(int)
    work_df = work_df.dropna(subset=["target"]).reset_index(drop=True)

    train_raw, test_raw = train_test_split(
        work_df, test_size=0.2, random_state=42, stratify=work_df["target"]
    )

    train_df, test_df = impute_with_train_medians(train_raw, test_raw, feature_cols)

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)
    logger.info("Train (%d lignes) et Test (%d lignes) enregistrés sans NaN.", len(train_df), len(test_df))


if __name__ == "__main__":
    run_preprocessing()