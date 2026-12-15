import logging
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.evaluate import check_quality_gate, evaluate_champion_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("training")

TRAIN_FEATURES_PATH = Path("data/features/train_features.csv")
VAL_FEATURES_PATH = Path("data/features/val_features.csv")
TEST_FEATURES_PATH = Path("data/features/test_features.csv")
MODEL_NAME = "modele-qualite-eau"
EXPERIMENT_NAME = "qualite_eau_mlops"
TRACKING_URI = "sqlite:///mlruns/mlflow.db"


def evaluate_predictions(y_true, y_pred, y_proba) -> dict[str, float]:
    """Calcule les métriques principales de classification binaire."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    except ValueError:
        metrics["roc_auc"] = 0.5
    return metrics


def tune_on_validation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> list[tuple[str, Pipeline, dict]]:
    """Optimise les hyperparamètres de chaque famille de modèles sur le jeu de validation."""
    candidates_grid = [
        (
            "baseline_log_reg",
            [
                (
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=c_val, max_iter=1500, random_state=42)),
                    ]),
                    {"model_type": "LogisticRegression", "C": c_val, "max_iter": 1500, "scaler": "StandardScaler"},
                )
                for c_val in (0.1, 1.0, 10.0)
            ],
        ),
        (
            "rf_classifier",
            [
                (
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=150,
                                max_depth=depth,
                                min_samples_leaf=2,
                                random_state=42,
                                n_jobs=-1,
                            ),
                        ),
                    ]),
                    {
                        "model_type": "RandomForestClassifier",
                        "n_estimators": 150,
                        "max_depth": depth,
                        "min_samples_leaf": 2,
                        "random_state": 42,
                    },
                )
                for depth in (8, 12, 16)
            ],
        ),
        (
            "hist_gb_classifier",
            [
                (
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "clf",
                            HistGradientBoostingClassifier(
                                max_iter=150,
                                max_depth=depth,
                                learning_rate=lr,
                                random_state=42,
                            ),
                        ),
                    ]),
                    {
                        "model_type": "HistGradientBoostingClassifier",
                        "max_iter": 150,
                        "max_depth": depth,
                        "learning_rate": lr,
                        "random_state": 42,
                    },
                )
                for depth, lr in ((4, 0.05), (6, 0.08), (8, 0.1))
            ],
        ),
    ]

    best_candidates: list[tuple[str, Pipeline, dict]] = []
    for run_name, configs in candidates_grid:
        best_val_f1 = -1.0
        chosen_pipe = None
        chosen_params: dict = {}
        for pipe, params in configs:
            pipe.fit(X_train, y_train)
            val_preds = pipe.predict(X_val)
            val_f1 = float(f1_score(y_val, val_preds, zero_division=0))
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                chosen_pipe = pipe
                chosen_params = params
        if chosen_pipe is not None:
            logger.info("Tuning [%s] -> meilleur val_f1=%.4f | params=%s", run_name, best_val_f1, chosen_params)
            best_candidates.append((run_name, chosen_pipe, chosen_params))

    return best_candidates


def run_training(
    train_path: Path = TRAIN_FEATURES_PATH,
    val_path: Path = VAL_FEATURES_PATH,
    test_path: Path = TEST_FEATURES_PATH,
    tracking_uri: str = TRACKING_URI,
) -> dict:
    """Entraîne, optimise sur validation, évalue sur test, trace dans MLflow et promeut @champion."""
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_val, y_val = val_df.drop(columns=["target"]), val_df["target"]
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    if y_train.nunique() < 2:
        raise ValueError(
            f"Impossible d'entraîner le modèle : 'y_train' ne contient qu'une seule classe ({y_train.unique().tolist()})."
        )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    tuned_candidates = tune_on_validation(X_train, y_train, X_val, y_val)
    run_results: list[dict] = []

    for run_name, model, params in tuned_candidates:
        with mlflow.start_run(run_name=run_name) as run:
            model.fit(X_train, y_train)

            train_metrics = evaluate_predictions(y_train, model.predict(X_train), model.predict_proba(X_train)[:, 1])
            val_metrics = evaluate_predictions(y_val, model.predict(X_val), model.predict_proba(X_val)[:, 1])
            test_metrics = evaluate_predictions(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])

            logged_metrics = {
                # Métriques principales sur le jeu de test (compatibilité dashboard/MLflow)
                "accuracy": test_metrics["accuracy"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "roc_auc": test_metrics["roc_auc"],
                # Métriques par jeu pour traçabilité du surapprentissage
                "train_f1": train_metrics["f1"],
                "train_roc_auc": train_metrics["roc_auc"],
                "val_f1": val_metrics["f1"],
                "val_roc_auc": val_metrics["roc_auc"],
                "overfit_gap_f1": train_metrics["f1"] - val_metrics["f1"],
            }

            mlflow.log_params(params)
            mlflow.set_tags({
                "feature_count": str(X_train.shape[1]),
                "split_strategy": "temporal",
                "target_rule": "IQBP_MED >= 60.0",
            })
            mlflow.log_metrics(logged_metrics)
            mlflow.sklearn.log_model(
                model,
                name="model",
                registered_model_name=MODEL_NAME,
                serialization_format="pickle",
            )

            logger.info(
                "Run %s | Val F1=%.4f | Test F1=%.4f | Acc=%.4f | AUC=%.4f | OverfitGap=%.4f",
                run_name,
                val_metrics["f1"],
                test_metrics["f1"],
                test_metrics["accuracy"],
                test_metrics["roc_auc"],
                logged_metrics["overfit_gap_f1"],
            )
            run_results.append({
                "run_id": run.info.run_id,
                "run_name": run_name,
                "val_f1": val_metrics["f1"],
                "test_metrics": test_metrics,
            })

    # Sélection basée sur le jeu de validation + barrière de qualité sur test
    ranked = sorted(run_results, key=lambda r: (r["val_f1"], r["test_metrics"]["roc_auc"]), reverse=True)
    best = ranked[0]
    gate_ok, gate_failures = check_quality_gate(best["test_metrics"])
    if not gate_ok:
        raise RuntimeError(f"Barrière de qualité non franchie par {best['run_name']} : {gate_failures}")

    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    run_to_version = {v.run_id: v.version for v in versions}

    champion_version = run_to_version.get(best["run_id"])
    if champion_version is not None:
        client.set_registered_model_alias(MODEL_NAME, "champion", champion_version)
        logger.info("Alias '@champion' -> %s v%s (%s)", MODEL_NAME, champion_version, best["run_name"])

    if len(ranked) > 1:
        challenger_version = run_to_version.get(ranked[1]["run_id"])
        if challenger_version is not None:
            client.set_registered_model_alias(MODEL_NAME, "challenger", challenger_version)
            logger.info("Alias '@challenger' -> %s v%s (%s)", MODEL_NAME, challenger_version, ranked[1]["run_name"])

    eval_report = evaluate_champion_model(
        tracking_uri=tracking_uri,
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
    )
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_artifact("reports/evaluation_report.json", artifact_path="evaluation")
        mlflow.log_artifact("reports/figures/model_evaluation.png", artifact_path="evaluation")

    return {
        "champion_version": champion_version,
        "champion_run_name": best["run_name"],
        "ranked_runs": ranked,
        "evaluation": eval_report,
    }


if __name__ == "__main__":
    run_training()
