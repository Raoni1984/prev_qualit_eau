import pandas as pd
import pytest

from src.features.build_features import engineer_features
from src.ingestion.ingest import merge_station_and_drainage
from src.preprocessing.preprocess import (
    impute_with_train_medians,
    preprocess_dataframe,
    split_train_val_test,
    validate_and_clean_features,
)


def test_merge_station_and_drainage_on_no_bqma():
    """Vérifie la jointure relationnelle gauche entre stations_p et ad_s sur NO_BQMA."""
    stations = pd.DataFrame(
        {"NO_BQMA": ["ST1", "ST2"], "IQBP_MED": [72.0, 45.0], "NH3_MED_MGL": [0.02, 0.12]}
    )
    drainage = pd.DataFrame(
        {
            "NO_BQMA": ["ST1", "ST1"],
            "SUPERF_QC_KM2": [150.0, 150.0],
            "PC_FORET": [65.0, 65.0],
        }
    )
    merged = merge_station_and_drainage(stations, drainage)
    assert len(merged) == 2
    assert merged.loc[merged["NO_BQMA"] == "ST1", "SUPERF_QC_KM2"].iloc[0] == 150.0
    assert pd.isna(merged.loc[merged["NO_BQMA"] == "ST2", "SUPERF_QC_KM2"].iloc[0])


def test_merge_missing_key_raises():
    """Vérifie qu'une absence de clé NO_BQMA lève ValueError."""
    with pytest.raises(ValueError):
        merge_station_and_drainage(pd.DataFrame({"A": [1]}), pd.DataFrame({"NO_BQMA": [1]}))


def test_impute_with_train_medians_no_data_leakage():
    """Vérifie que la médiane est calculée uniquement sur train et non influencée par test."""
    cols = ["NH3_MED_MGL", "CF_MED_UFC"]
    train_df = pd.DataFrame({"NH3_MED_MGL": [1.0, 2.0, 3.0], "CF_MED_UFC": [10.0, 20.0, 30.0]})
    test_df_a = pd.DataFrame({"NH3_MED_MGL": [None, 4.0], "CF_MED_UFC": [None, 40.0]})
    test_df_b = pd.DataFrame({"NH3_MED_MGL": [None, 10000.0], "CF_MED_UFC": [None, 99999.0]})

    _, out_a = impute_with_train_medians(train_df, test_df_a, cols)
    _, out_b = impute_with_train_medians(train_df, test_df_b, cols)

    assert out_a.loc[0, "NH3_MED_MGL"] == 2.0
    assert out_b.loc[0, "NH3_MED_MGL"] == 2.0
    assert not out_a.isna().any().any()
    assert not out_b.isna().any().any()


def test_validate_and_clean_features_enforces_domain_bounds():
    """Vérifie la suppression des valeurs négatives et le bornage des pourcentages à 100."""
    df = pd.DataFrame({"NH3_MED_MGL": [-0.5, 0.04], "PC_FORET": [-10.0, 120.0]})
    cleaned = validate_and_clean_features(df, ["NH3_MED_MGL", "PC_FORET"])
    assert pd.isna(cleaned.loc[0, "NH3_MED_MGL"])
    assert pd.isna(cleaned.loc[0, "PC_FORET"])
    assert cleaned.loc[1, "PC_FORET"] == 100.0


def test_split_train_val_test_temporal_and_stratified_fallback():
    """Vérifie la séparation temporelle puis le repli stratifié 70/15/15."""
    df_small = pd.DataFrame({"x": list(range(40)), "target": [0, 1] * 20})
    tr, va, te, strategy = split_train_val_test(df_small, year_series=None)
    assert strategy == "stratified_70_15_15"
    assert len(tr) + len(va) + len(te) == 40

    n_rows = 240
    df_large = pd.DataFrame({"x": list(range(n_rows)), "target": [0, 1] * (n_rows // 2)})
    years = pd.Series(([2018] * 120) + ([2021] * 60) + ([2024] * 60))
    tr_t, va_t, te_t, strategy_t = split_train_val_test(df_large, year_series=years)
    assert strategy_t.startswith("temporal")
    assert len(tr_t) == 120 and len(va_t) == 60 and len(te_t) == 60


def test_engineer_features_computes_expected_columns():
    """Vérifie que build_features produit les 18 variables attendues sans NaN."""
    raw = pd.DataFrame(
        [
            {
                "NH3_MED_MGL": 0.03,
                "CHLA_MED_UGL": 2.5,
                "CF_MED_UFC": 99.0,
                "MES_MED_MGL": 6.0,
                "NOX_MED_MGL": 0.3,
                "PTOT_MED_MGL": 0.04,
                "NTOT_MED_MGL": 0.8,
                "SUPERF_QC_KM2": 200.0,
                "PC_FORET": 49.0,
                "PC_AGRICOLE": 30.0,
                "PC_ANTHROPIQUE": 5.0,
                "PC_AQUATIQUE": 2.0,
                "target": 1,
            }
        ]
    )
    out = engineer_features(raw)
    assert out.shape == (1, 19)
    assert out["PRESSION_ANTHROPIQUE_TOTALE"].iloc[0] == 35.0
    assert out["RATIO_AGRI_FORET"].iloc[0] == pytest.approx(0.6)
    assert not out.isna().any().any()


def test_preprocess_dataframe_valid_output_without_nan():
    """Vérifie que preprocess_dataframe produit une cible binaire et aucune valeur manquante."""
    df = pd.DataFrame(
        {
            "IQBP_MED": [45.0, 75.0, 50.0, 82.0, 30.0, 90.0],
            "COL_A": [1.0, 2.0, None, 4.0, 5.0, 6.0],
            "COL_B": [10.0, None, 30.0, 40.0, 50.0, 60.0],
            "COL_C": [0.1, 0.2, 0.3, None, 0.5, 0.6],
        }
    )
    processed = preprocess_dataframe(df)

    assert "target" in processed.columns
    assert set(processed["target"].unique()).issubset({0, 1})
    assert not processed.isna().any().any()


def test_preprocess_dataframe_missing_columns_raises():
    """Vérifie qu'un jeu de données incomplet lève une erreur explicite."""
    invalid_df = pd.DataFrame({"col_invalide": [1, 2, 3]})
    with pytest.raises(ValueError):
        preprocess_dataframe(invalid_df)
