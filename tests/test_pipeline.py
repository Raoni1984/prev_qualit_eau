from pathlib import Path

import mlflow.sklearn
import pandas as pd

from src.preprocessing.preprocess import preprocess_dataframe


def test_preprocess_dataframe_sem_nan():
    df_fake = pd.DataFrame({
        "IQBP_MED": [75.0, 40.0, 82.0, 30.0, 65.0, 50.0, 90.0, 20.0],
        "NH3_MED_MGL": [0.02, None, 0.01, 0.25, 0.03, 0.10, None, 0.40],
        "CHLA_MED_UGL": [1.0, 5.0, 0.8, 12.0, 2.0, 4.0, 0.5, 15.0],
        "CF_MED_UFC": [50.0, 500.0, 30.0, 1200.0, 80.0, 300.0, 20.0, 2000.0],
        "MES_MED_MGL": [3.0, 15.0, 2.0, 40.0, 5.0, 10.0, 1.5, 60.0],
        "PTOT_MED_MGL": [0.01, 0.08, 0.01, 0.15, 0.02, 0.05, 0.01, 0.20],
        "LATITUDE": [46.8, 45.5, 48.4, 46.1, 47.2, 45.9, 49.1, 46.5],
        "LONGITUDE": [-71.2, -73.5, -71.0, -72.3, -70.8, -74.0, -68.2, -71.9],
    })
    out = preprocess_dataframe(df_fake)
    assert "target" in out.columns
    assert set(out["target"].unique()).issubset({0, 1})
    assert out.isna().sum().sum() == 0


def test_arquivos_processados_existem_e_sem_nan():
    for path_str in ["data/processed/train.csv", "data/processed/test.csv"]:
        p = Path(path_str)
        assert p.exists(), f"Arquivo ausente: {path_str}"
        df = pd.read_csv(p)
        assert len(df) > 0
        assert "target" in df.columns
        assert df.isna().sum().sum() == 0


def test_carregar_modelo_champion_mlflow():
    db_path = Path("mlruns/mlflow.db")
    assert db_path.exists(), "mlruns/mlflow.db não encontrado"
    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
    model = mlflow.sklearn.load_model("models:/modele-qualite-eau@champion")
    assert model is not None