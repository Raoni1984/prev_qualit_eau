import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import BASE_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("preprocessing")

IN_PATH = Path("data/processed/raw_clean.csv")
TRAIN_PATH = Path("data/processed/train.csv")
VAL_PATH = Path("data/processed/val.csv")
TEST_PATH = Path("data/processed/test.csv")
MEDIANS_PATH = Path("data/processed/train_medians.json")
SUMMARY_PATH = Path("reports/preprocessing_summary.json")


def impute_with_train_medians(
    train_df: pd.DataFrame,
    other_df: pd.DataFrame,
    cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcule la médiane uniquement sur train_df et l'applique sur train_df et other_df."""
    train_out = train_df.copy()
    other_out = other_df.copy()

    for col in cols:
        mediana = train_out[col].median()
        if pd.isna(mediana):
            mediana = 0.0
        train_out[col] = train_out[col].fillna(mediana)
        other_out[col] = other_out[col].fillna(mediana)

    return train_out, other_out


def compute_train_medians(train_df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    """Calcule et retourne le dictionnaire des médianes d'imputation depuis train_df."""
    medians: dict[str, float] = {}
    for col in cols:
        med = train_df[col].median()
        medians[col] = round(float(0.0 if pd.isna(med) else med), 6)
    return medians


def apply_medians(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Applique des médianes pré-calculées à un DataFrame sans recalculer sur celui-ci."""
    out = df.copy()
    for col, med in medians.items():
        if col in out.columns:
            out[col] = out[col].fillna(med)
    return out


def validate_and_clean_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Valide les types numériques et applique les bornes physiques métier (sans valeurs négatives)."""
    cleaned = df.copy()
    for col in feature_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        # Les concentrations, superficies et pourcentages ne peuvent pas être négatifs
        cleaned.loc[cleaned[col] < 0, col] = pd.NA
        if col.startswith("PC_"):
            cleaned.loc[cleaned[col] > 100.0, col] = 100.0
    return cleaned


def build_target(df: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    """Construit la cible binaire à partir de IQBP_MED >= 60.0 si disponible."""
    if "IQBP_MED" in df.columns and df["IQBP_MED"].notna().sum() > 0:
        serie = pd.to_numeric(df["IQBP_MED"], errors="coerce")
        seuil = 60.0
    else:
        serie = pd.to_numeric(df[feature_cols[0]], errors="coerce")
        seuil = float(serie.median())

    return (serie >= seuil).astype("Int64")


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Prépare un DataFrame générique exploitable en conservant les variables numériques sans NaN."""
    available_base = [c for c in BASE_FEATURES if c in df.columns]
    if len(available_base) >= 4:
        feature_cols = available_base
        work_df = validate_and_clean_features(df[feature_cols], feature_cols)
    else:
        num_df = df.select_dtypes(include=["number"]).copy().dropna(axis=1, how="all")
        if num_df.shape[1] < 2:
            raise ValueError("Pas assez de colonnes numériques exploitables dans le CSV.")
        num_df = num_df.dropna(thresh=max(1, int(num_df.shape[1] * 0.6)))
        feature_cols = [c for c in num_df.columns if c not in {"IQBP_MED", "IQBP_MOY", "IQBP_N", "ANNEE"}][:12]
        if not feature_cols:
            feature_cols = list(num_df.columns[:6])
        work_df = num_df[feature_cols].copy()

    work_df["target"] = build_target(df.loc[work_df.index], feature_cols)
    work_df = work_df.dropna(subset=["target"]).copy()
    work_df["target"] = work_df["target"].astype(int)

    for col in feature_cols:
        mediana = work_df[col].median()
        work_df[col] = work_df[col].fillna(0.0 if pd.isna(mediana) else mediana)

    return work_df.dropna().reset_index(drop=True)


def split_train_val_test(
    work_df: pd.DataFrame,
    year_series: pd.Series | None = None,
    train_max_year: int = 2020,
    val_max_year: int = 2022,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Découpe en Train / Validation / Test de façon temporelle (ou stratifiée en repli)."""
    if year_series is not None and year_series.notna().all():
        years = pd.to_numeric(year_series, errors="coerce")
        train_mask = years <= train_max_year
        val_mask = (years > train_max_year) & (years <= val_max_year)
        test_mask = years > val_max_year

        if train_mask.sum() >= 100 and val_mask.sum() >= 50 and test_mask.sum() >= 50:
            return (
                work_df.loc[train_mask].reset_index(drop=True),
                work_df.loc[val_mask].reset_index(drop=True),
                work_df.loc[test_mask].reset_index(drop=True),
                f"temporal (train<={train_max_year}, val={train_max_year+1}-{val_max_year}, test>{val_max_year})",
            )

    train_df, temp_df = train_test_split(
        work_df, test_size=0.30, random_state=random_state, stratify=work_df["target"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=random_state, stratify=temp_df["target"]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        "stratified_70_15_15",
    )


def run_preprocessing(
    in_path: Path = IN_PATH,
    train_path: Path = TRAIN_PATH,
    val_path: Path = VAL_PATH,
    test_path: Path = TEST_PATH,
    medians_path: Path = MEDIANS_PATH,
    summary_path: Path = SUMMARY_PATH,
) -> None:
    """Exécute la validation, la séparation Train/Val/Test et l'imputation sans data leakage."""
    logger.info("Chargement de %s", in_path)
    df = pd.read_csv(in_path, low_memory=False)

    missing_cols = [c for c in BASE_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonnes attendues absentes de {in_path} : {missing_cols}")
    if "IQBP_MED" not in df.columns:
        raise ValueError("Colonne cible 'IQBP_MED' absente du jeu de données.")

    df["IQBP_MED"] = pd.to_numeric(df["IQBP_MED"], errors="coerce")
    valid_df = df[df["IQBP_MED"].notna()].copy().reset_index(drop=True)

    # Déduplication de sécurité sur station + année si disponible
    dedup_subset = [c for c in ["NO_BQMA", "ANNEE"] if c in valid_df.columns]
    before_dedup = len(valid_df)
    if dedup_subset:
        valid_df = valid_df.drop_duplicates(subset=dedup_subset).reset_index(drop=True)
    duplicates_removed = before_dedup - len(valid_df)

    work_df = validate_and_clean_features(valid_df[BASE_FEATURES], BASE_FEATURES)
    work_df["target"] = (valid_df["IQBP_MED"] >= 60.0).astype(int)

    if work_df["target"].nunique() < 2:
        raise ValueError("La cible 'target' doit contenir au moins deux classes pour l'entraînement.")

    year_series = valid_df["ANNEE"] if "ANNEE" in valid_df.columns else None
    train_raw, val_raw, test_raw, split_strategy = split_train_val_test(work_df, year_series)

    missing_before_imputation = {
        col: int(work_df[col].isna().sum()) for col in BASE_FEATURES
    }

    medians = compute_train_medians(train_raw, BASE_FEATURES)
    train_df = apply_medians(train_raw, medians)
    val_df = apply_medians(val_raw, medians)
    test_df = apply_medians(test_raw, medians)

    for path, frame in [(train_path, train_df), (val_path, val_df), (test_path, test_df)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    medians_path.parent.mkdir(parents=True, exist_ok=True)
    medians_path.write_text(json.dumps(medians, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "split_strategy": split_strategy,
        "total_valid_iqbp_rows": int(before_dedup),
        "duplicates_removed": int(duplicates_removed),
        "features": BASE_FEATURES,
        "missing_values_before_imputation": missing_before_imputation,
        "train_medians": medians,
        "splits": {
            "train": {"rows": int(len(train_df)), "target_positive_rate": round(float(train_df["target"].mean()), 4)},
            "val": {"rows": int(len(val_df)), "target_positive_rate": round(float(val_df["target"].mean()), 4)},
            "test": {"rows": int(len(test_df)), "target_positive_rate": round(float(test_df["target"].mean()), 4)},
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Split [%s] -> Train=%d | Val=%d | Test=%d (sans NaN, médianes train sauvegardées)",
        split_strategy,
        len(train_df),
        len(val_df),
        len(test_df),
    )


if __name__ == "__main__":
    run_preprocessing()
