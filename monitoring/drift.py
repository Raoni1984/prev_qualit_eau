import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("monitoring")

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
REPORT_PATH = Path("reports/drift_report.json")


def compute_psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Calcule un PSI simple entre une série de référence et une série courante."""
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref.dropna(), quantiles))
    if len(edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(ref.dropna(), bins=edges)
    cur_counts, _ = np.histogram(cur.dropna(), bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def simulate_drifted_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Simule un décalage de distribution sur quelques variables clés."""
    drifted = df.copy()
    if "NH3_MED_MGL" in drifted.columns:
        drifted["NH3_MED_MGL"] = drifted["NH3_MED_MGL"] * 3.0 + 0.15
    if "CF_MED_UFC" in drifted.columns:
        drifted["CF_MED_UFC"] = drifted["CF_MED_UFC"] * 2.5 + 100.0
    return drifted


def analyse_drift_impact(drifted_cols: list[str], feature_results: dict) -> dict:
    """Évalue les conséquences potentielles de la dérive et recommande une action corrective."""
    # Identifie l'ampleur maximale du PSI observé sur le lot analysé
    max_psi = max((item["psi"] for item in feature_results.values()), default=0.0)

    if not drifted_cols:
        return {
            "severity": "aucune",
            "max_psi": round(float(max_psi), 4),
            "consequences": (
                "Aucune dérive significative détectée : la distribution courante reste alignée "
                "avec la référence d'entraînement."
            ),
            "corrective_action": "Maintenir la supervision standard et le modèle @champion actif.",
        }

    critical_vars = [col for col in drifted_cols if col in {"NH3_MED_MGL", "CF_MED_UFC", "IQBP_MED"}]
    if max_psi >= 0.25 or critical_vars:
        severity = "elevee"
        consequences = (
            f"Dérive marquée sur {drifted_cols} (PSI max = {max_psi:.4f}). "
            "Risque accru de baisse de précision ou de biais dans la prédiction de la qualité "
            "de l'eau (seuil IQBP_MED >= 60.0) et d'écart par rapport aux conditions de référence."
        )
        corrective_action = (
            "Vérifier les données/stations sources, réévaluer les performances du modèle sur des "
            "données récentes et déclencher un réentraînement ou un rollback contrôlé via @champion."
        )
    else:
        severity = "moderee"
        consequences = (
            f"Dérive modérée détectée sur {drifted_cols} (PSI max = {max_psi:.4f}). "
            "La fiabilité des probabilités prédites peut commencer à fléchir sur certains profils."
        )
        corrective_action = (
            "Renforcer la surveillance des métriques et planifier une vérification complémentaire "
            "avant tout réentraînement."
        )

    return {
        "severity": severity,
        "max_psi": round(float(max_psi), 4),
        "consequences": consequences,
        "corrective_action": corrective_action,
    }


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame, label: str) -> dict:
    """Évalue la dérive des données colonne par colonne ainsi que son impact."""
    feature_cols = [c for c in ref_df.columns if c != "target" and c in cur_df.columns]
    results = {}
    drifted_cols = []

    for col in feature_cols:
        ref_col = ref_df[col].dropna()
        cur_col = cur_df[col].dropna()
        psi = compute_psi(ref_col, cur_col)
        is_drifted = psi >= 0.2

        results[col] = {
            "ref_mean": round(float(ref_col.mean()), 4),
            "cur_mean": round(float(cur_col.mean()), 4),
            "ref_median": round(float(ref_col.median()), 4),
            "cur_median": round(float(cur_col.median()), 4),
            "psi": round(psi, 4),
            "drift_detected": is_drifted,
        }
        if is_drifted:
            drifted_cols.append(col)

    impact = analyse_drift_impact(drifted_cols, results)
    summary = {
        "scenario": label,
        "drifted_features_count": len(drifted_cols),
        "drifted_features": drifted_cols,
        "impact_analysis": impact,
        "features": results,
    }
    logger.info(
        "[%s] Variables en dérive (PSI >= 0.2): %s | Sévérité: %s | Action: %s",
        label,
        drifted_cols,
        impact["severity"],
        impact["corrective_action"],
    )
    return summary


def run_monitoring() -> None:
    """Exécute la comparaison entre référence (train) et données courantes / simulées."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    simulated_df = simulate_drifted_batch(test_df)

    report = {
        "test_vs_train": evaluate_drift(train_df, test_df, "test_vs_train"),
        "simulated_drift_vs_train": evaluate_drift(
            train_df, simulated_df, "simulated_drift_vs_train"
        ),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Rapport de drift enregistré dans %s", REPORT_PATH)


if __name__ == "__main__":
    run_monitoring()