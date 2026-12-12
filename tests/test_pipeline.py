import pandas as pd
import pytest

from src.preprocessing.preprocess import impute_with_train_medians, preprocess_dataframe


def test_impute_with_train_medians_no_data_leakage():
    # Vérifie que la médiane est calculée uniquement sur train et non influencée par test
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


def test_preprocess_dataframe_valid_output_without_nan():
    # Vérifie que preprocess_dataframe produit une cible binaire et aucune valeur manquante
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
    # Vérifie qu'un jeu de données incomplet lève une erreur explicite
    invalid_df = pd.DataFrame({"col_invalide": [1, 2, 3]})
    with pytest.raises(ValueError):
        preprocess_dataframe(invalid_df)