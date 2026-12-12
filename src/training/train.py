import logging
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("training")

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
MODEL_NAME = "modele-qualite-eau"
EXPERIMENT_NAME = "qualite_eau_mlops"


def evaluate_predictions(y_true, y_pred, y_proba) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    except ValueError:
        metrics["roc_auc"] = 0.5
    return metrics


def run_training() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    candidates = [
        (
            "baseline_log_reg",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ]),
            {"model_type": "LogisticRegression", "imputer": "median", "max_iter": 1000},
        ),
        (
            "rf_classifier",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
            ]),
            {"model_type": "RandomForestClassifier", "imputer": "median", "n_estimators": 100, "random_state": 42},
        ),
    ]

    best_f1 = -1.0
    best_run_id = None
    best_run_name = None

    for run_name, model, params in candidates:
        with mlflow.start_run(run_name=run_name) as run:
            # Vérifie qu'au moins deux classes sont présentes avant l'entraînement
            if y_train.nunique() < 2:
                raise ValueError(
                    f"Impossible d'entraîner le modèle : 'y_train' ne contient qu'une seule classe ({y_train.unique().tolist()})."
                )
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(y_test, preds, proba)

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME, serialization_format="pickle",)

            logger.info("Run %s | F1=%.4f | Acc=%.4f | AUC=%.4f", run_name, metrics["f1"], metrics["accuracy"], metrics["roc_auc"])
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_run_id = run.info.run_id
                best_run_name = run_name

    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    champion_version = None
    for v in versions:
        if v.run_id == best_run_id:
            champion_version = v.version
            break

    if champion_version is not None:
        client.set_registered_model_alias(MODEL_NAME, "champion", champion_version)
        logger.info("Alias 'champion' -> %s v%s (%s)", MODEL_NAME, champion_version, best_run_name)


if __name__ == "__main__":
    run_training()