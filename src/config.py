from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")

BASE_FEATURES = [
    "NH3_MED_MGL",
    "CHLA_MED_UGL",
    "CF_MED_UFC",
    "MES_MED_MGL",
    "NOX_MED_MGL",
    "PTOT_MED_MGL",
    "NTOT_MED_MGL",
    "SUPERF_QC_KM2",
    "PC_FORET",
    "PC_AGRICOLE",
    "PC_ANTHROPIQUE",
    "PC_AQUATIQUE",
]

ENGINEERED_FEATURES = [
    "LOG1P_CF",
    "LOG1P_NH3",
    "LOG1P_PTOT",
    "RATIO_N_P",
    "PRESSION_ANTHROPIQUE_TOTALE",
    "RATIO_AGRI_FORET",
]

ALL_MODEL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Charge la configuration YAML centrale du projet MLOps."""
    if not config_path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}
