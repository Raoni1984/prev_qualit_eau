import numpy as np
import pandas as pd

from src.monitoring.dashboard import build_html_dashboard, parse_prometheus_metrics
from src.monitoring.drift import (
    analyse_drift_impact,
    compute_ks_pvalue,
    compute_psi,
    evaluate_drift,
    simulate_drifted_batch,
)


def test_compute_psi_identical_series_is_zero():
    """Vérifie que deux distributions identiques produisent un PSI nul."""
    serie = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    assert compute_psi(serie, serie) == 0.0
    assert compute_ks_pvalue(serie, serie) == 1.0


def test_compute_psi_constant_reference_detects_shift():
    """Vérifie la détection de dérive même lorsque la référence est constante."""
    ref = pd.Series([0.0] * 50)
    cur_same = pd.Series([0.0] * 50)
    cur_shifted = pd.Series([10.0] * 50)

    assert compute_psi(ref, cur_same) == 0.0
    assert compute_psi(ref, cur_shifted) >= 0.2


def test_simulate_drifted_batch_and_evaluate_drift():
    """Vérifie que la simulation réaliste déclenche le seuil PSI >= 0.2 et conserve la cohérence PC_*."""
    rng = np.random.default_rng(42)
    n = 120
    df_ref = pd.DataFrame(
        {
            "NH3_MED_MGL": rng.uniform(0.01, 0.08, size=n),
            "CHLA_MED_UGL": rng.uniform(0.5, 5.0, size=n),
            "CF_MED_UFC": rng.uniform(10.0, 300.0, size=n),
            "MES_MED_MGL": rng.uniform(1.0, 12.0, size=n),
            "NOX_MED_MGL": rng.uniform(0.05, 0.8, size=n),
            "PTOT_MED_MGL": rng.uniform(0.01, 0.06, size=n),
            "NTOT_MED_MGL": rng.uniform(0.2, 1.2, size=n),
            "SUPERF_QC_KM2": rng.uniform(50.0, 500.0, size=n),
            "PC_FORET": rng.uniform(40.0, 70.0, size=n),
            "PC_AGRICOLE": rng.uniform(5.0, 25.0, size=n),
            "PC_ANTHROPIQUE": rng.uniform(1.0, 10.0, size=n),
            "PC_AQUATIQUE": rng.uniform(0.5, 5.0, size=n),
            "target": [0, 1] * (n // 2),
        }
    )
    df_drifted = simulate_drifted_batch(df_ref)
    assert (df_drifted["PC_FORET"] >= 0.0).all()
    assert (df_drifted["PC_AGRICOLE"] <= 100.0).all()

    summary = evaluate_drift(df_ref, df_drifted, "simulated_test")
    assert summary["drifted_features_count"] >= 5
    assert summary["impact_analysis"]["severity"] == "elevee"
    assert summary["impact_analysis"]["max_psi"] >= 0.2


def test_analyse_drift_impact_moderate_and_none():
    """Vérifie les niveaux de sévérité 'aucune' et 'moderee' de l'analyse d'impact."""
    none_impact = analyse_drift_impact([], {"PC_FORET": {"psi": 0.0}})
    assert none_impact["severity"] == "aucune"

    mod_impact = analyse_drift_impact(["PC_FORET"], {"PC_FORET": {"psi": 0.22}})
    assert mod_impact["severity"] == "moderee"


def test_parse_prometheus_metrics_and_build_html_escapes_errors():
    """Vérifie le parsing Prometheus et l'échappement HTML des erreurs réseau."""
    raw_metrics = (
        "# HELP api_requests_total Total\n"
        "api_requests_total 5\n"
        'model_predictions_total{classe="1"} 3\n'
    )
    parsed = parse_prometheus_metrics(raw_metrics)
    assert parsed["api_requests_total"] == 5.0
    assert parsed['model_predictions_total{classe="1"}'] == 3.0

    html_out = build_html_dashboard(
        parsed, "<urlopen error timed out>", None, snapshot_used=True
    )
    assert "api_requests_total" in html_out
    assert "&lt;urlopen error timed out&gt;" in html_out
