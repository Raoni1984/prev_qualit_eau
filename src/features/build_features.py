import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ALL_MODEL_FEATURES, BASE_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("features")

TRAIN_IN = Path("data/processed/train.csv")
VAL_IN = Path("data/processed/val.csv")
TEST_IN = Path("data/processed/test.csv")

TRAIN_OUT = Path("data/features/train_features.csv")
VAL_OUT = Path("data/features/val_features.csv")
TEST_OUT = Path("data/features/test_features.csv")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule de façon déterministe les variables dérivées pour l'entraînement et l'inférence."""
    missing = [col for col in BASE_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Variables de base manquantes pour le Feature Engineering : {missing}")

    out = df[BASE_FEATURES].copy()
    out["LOG1P_CF"] = np.log1p(np.clip(out["CF_MED_UFC"].astype(float), 0.0, None))
    out["LOG1P_NH3"] = np.log1p(np.clip(out["NH3_MED_MGL"].astype(float), 0.0, None))
    out["LOG1P_PTOT"] = np.log1p(np.clip(out["PTOT_MED_MGL"].astype(float), 0.0, None))
    out["RATIO_N_P"] = out["NTOT_MED_MGL"].astype(float) / (
        np.clip(out["PTOT_MED_MGL"].astype(float), 0.0, None) + 1e-3
    )
    out["PRESSION_ANTHROPIQUE_TOTALE"] = (
        out["PC_AGRICOLE"].astype(float) + out["PC_ANTHROPIQUE"].astype(float)
    )
    out["RATIO_AGRI_FORET"] = out["PC_AGRICOLE"].astype(float) / (
        np.clip(out["PC_FORET"].astype(float), 0.0, None) + 1.0
    )

    ordered = out[ALL_MODEL_FEATURES].copy()
    if "target" in df.columns:
        ordered["target"] = df["target"].astype(int).values
    return ordered


def run_feature_engineering(
    splits: list[tuple[Path, Path]] | None = None,
) -> list[Path]:
    """Génère les jeux de features dérivées dans data/features/."""
    pairs = splits or [
        (TRAIN_IN, TRAIN_OUT),
        (VAL_IN, VAL_OUT),
        (TEST_IN, TEST_OUT),
    ]
    outputs: list[Path] = []
    for in_path, out_path in pairs:
        if not in_path.exists():
            raise FileNotFoundError(f"Fichier prétraité introuvable : {in_path}")
        df = pd.read_csv(in_path)
        featured = engineer_features(df)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        featured.to_csv(out_path, index=False)
        logger.info(
            "Features générées : %s -> %s (%d lignes × %d colonnes)",
            in_path,
            out_path,
            len(featured),
            len(featured.columns),
        )
        outputs.append(out_path)
    return outputs


if __name__ == "__main__":
    run_feature_engineering()
