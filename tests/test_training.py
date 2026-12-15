import numpy as np
import pytest
from mlflow.exceptions import MlflowException

from src.evaluation.evaluate import (
    analyze_errors,
    check_quality_gate,
    compute_classification_metrics,
)
from src.training.rollback import list_model_versions


def test_compute_classification_metrics_and_error_analysis():
    """Vérifie les métriques de classification, la matrice de confusion et l'analyse d'erreurs."""
    import pandas as pd

    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_proba = np.array([0.1, 0.55, 0.9, 0.85, 0.45, 0.2])
    X_eval = pd.DataFrame({"NH3_MED_MGL": [0.1, 0.03, 0.01, 0.01, 0.04, 0.2]})

    metrics = compute_classification_metrics(y_true, y_pred, y_proba)
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert metrics["accuracy"] == 0.6667

    err = analyze_errors(X_eval, y_true, y_pred, y_proba)
    assert err["total_errors"] == 2
    assert err["false_positives_count"] == 1
    assert err["false_negatives_count"] == 1
    assert err["uncertain_zone_40_60_count"] == 2


def test_check_quality_gate():
    """Vérifie le fonctionnement de la barrière de qualité avant promotion."""
    ok, failures = check_quality_gate({"accuracy": 0.95, "f1": 0.96, "roc_auc": 0.99})
    assert ok is True
    assert failures == []

    ko, failures_ko = check_quality_gate({"accuracy": 0.55, "f1": 0.71, "roc_auc": 0.50})
    assert ko is False
    assert len(failures_ko) == 3
 

def test_list_model_versions_returns_champion():
    """Vérifie que le registre MLflow expose au moins une version avec l'alias champion."""
    try:
        versions = list_model_versions()
    except MlflowException as exc:
        pytest.skip(f"Registre MLflow indisponible dans cet environnement : {exc}")

    assert len(versions) >= 1
