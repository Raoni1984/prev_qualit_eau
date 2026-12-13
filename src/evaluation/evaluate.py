import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("evaluation")

TRACKING_URI = "sqlite:///mlruns/mlflow.db"
CHAMPION_URI = "models:/modele-qualite-eau@champion"
TRAIN_FEATURES_PATH = Path("data/features/train_features.csv")
VAL_FEATURES_PATH = Path("data/features/val_features.csv")
TEST_FEATURES_PATH = Path("data/features/test_features.csv")
EVAL_REPORT_PATH = Path("reports/evaluation_report.json")
EVAL_FIGURE_PATH = Path("reports/figures/model_evaluation.png")


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict:
    """Calcule l'ensemble des métriques de classification binaire et la matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_proba)), 4)
        except ValueError:
            metrics["roc_auc"] = 0.5
    else:
        metrics["roc_auc"] = 0.5
    return metrics


def analyze_errors(
    X_eval: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict:
    """Analyse les faux positifs, faux négatifs et profils d'erreur sur le jeu de test."""
    y_true_arr = np.asarray(y_true)
    fp_mask = (y_true_arr == 0) & (y_pred == 1)
    fn_mask = (y_true_arr == 1) & (y_pred == 0)
    err_mask = fp_mask | fn_mask

    key_cols = [
        c
        for c in ["NH3_MED_MGL", "CF_MED_UFC", "CHLA_MED_UGL", "PTOT_MED_MGL", "PC_AGRICOLE"]
        if c in X_eval.columns
    ]

    fp_profile = (
        {c: round(float(X_eval.loc[fp_mask, c].mean()), 4) for c in key_cols}
        if fp_mask.any()
        else {}
    )
    fn_profile = (
        {c: round(float(X_eval.loc[fn_mask, c].mean()), 4) for c in key_cols}
        if fn_mask.any()
        else {}
    )

    uncertain_count = int(np.sum((y_proba >= 0.4) & (y_proba <= 0.6)))
    return {
        "total_samples": int(len(y_true_arr)),
        "total_errors": int(err_mask.sum()),
        "error_rate": round(float(err_mask.mean()), 4),
        "false_positives_count": int(fp_mask.sum()),
        "false_negatives_count": int(fn_mask.sum()),
        "uncertain_zone_40_60_count": uncertain_count,
        "false_positives_mean_profile": fp_profile,
        "false_negatives_mean_profile": fn_profile,
    }


def check_quality_gate(
    metrics: dict,
    min_accuracy: float = 0.85,
    min_f1: float = 0.85,
    min_roc_auc: float = 0.90,
) -> tuple[bool, list[str]]:
    """Vérifie qu'un modèle respecte les seuils minimaux de qualité avant promotion."""
    failures: list[str] = []
    if metrics.get("accuracy", 0.0) < min_accuracy:
        failures.append(f"accuracy={metrics.get('accuracy')} < {min_accuracy}")
    if metrics.get("f1", 0.0) < min_f1:
        failures.append(f"f1={metrics.get('f1')} < {min_f1}")
    if metrics.get("roc_auc", 0.0) < min_roc_auc:
        failures.append(f"roc_auc={metrics.get('roc_auc')} < {min_roc_auc}")
    return len(failures) == 0, failures


def generate_evaluation_figure(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    model_label: str,
    output_path: Path = EVAL_FIGURE_PATH,
) -> Path:
    """Génère le graphique PNG (matrice de confusion + courbe ROC) du modèle évalué."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_val = roc_auc_score(y_true, y_proba)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=160)

    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Prédit 0 (Dégradée)", "Prédit 1 (Conforme)"])
    ax1.set_yticklabels(["Réel 0 (Dégradée)", "Réel 1 (Conforme)"])
    ax1.set_title(f"Matrice de confusion ({model_label})", fontsize=11, fontweight="bold")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax1.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "#0f172a",
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    ax2.plot(fpr, tpr, color="#2563eb", linewidth=2.2, label=f"ROC (AUC = {auc_val:.4f})")
    ax2.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", label="Aléatoire (AUC = 0.50)")
    ax2.set_xlabel("Taux de faux positifs (FPR)")
    ax2.set_ylabel("Taux de vrais positifs (TPR)")
    ax2.set_title("Courbe ROC sur le jeu de test temporel", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right")

    fig.suptitle(
        "Évaluation du modèle @champion — Qualité de l'eau (IQBP_MED >= 60.0)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_champion_model(
    tracking_uri: str = TRACKING_URI,
    model_uri: str = CHAMPION_URI,
    train_path: Path = TRAIN_FEATURES_PATH,
    val_path: Path = VAL_FEATURES_PATH,
    test_path: Path = TEST_FEATURES_PATH,
    report_path: Path = EVAL_REPORT_PATH,
    figure_path: Path = EVAL_FIGURE_PATH,
) -> dict:
    """Évalue le modèle @champion sur Train/Val/Test, vérifie le surapprentissage et exporte le rapport."""
    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.sklearn.load_model(model_uri)

    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    mv = client.get_model_version_by_alias("modele-qualite-eau", "champion")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    split_metrics: dict[str, dict] = {}
    test_preds = None
    test_proba = None
    X_test_ref = None
    y_test_ref = None

    for name, frame in [("train", train_df), ("val", val_df), ("test", test_df)]:
        X = frame.drop(columns=["target"])
        y = frame["target"]
        preds = model.predict(X)
        proba = model.predict_proba(X)[:, 1]
        split_metrics[name] = compute_classification_metrics(y, preds, proba)
        if name == "test":
            X_test_ref = X
            y_test_ref = y
            test_preds = preds
            test_proba = proba

    overfit_gap = round(split_metrics["train"]["f1"] - split_metrics["test"]["f1"], 4)
    error_analysis = analyze_errors(X_test_ref, y_test_ref, test_preds, test_proba)
    gate_passed, gate_failures = check_quality_gate(split_metrics["test"])

    generate_evaluation_figure(
        y_test_ref,
        test_preds,
        test_proba,
        model_label=f"v{mv.version} @champion",
        output_path=figure_path,
    )

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model_uri": model_uri,
        "champion_version": str(mv.version),
        "champion_run_id": mv.run_id,
        "splits": split_metrics,
        "overfitting_check": {
            "train_minus_test_f1": overfit_gap,
            "status": "acceptable" if abs(overfit_gap) <= 0.05 else "surapprentissage_detecte",
        },
        "quality_gate": {
            "passed": gate_passed,
            "failures": gate_failures,
        },
        "error_analysis_test": error_analysis,
        "figure_path": str(figure_path),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Évaluation @champion v%s | Test F1=%.4f | AUC=%.4f | Gap=%.4f | Gate=%s",
        mv.version,
        split_metrics["test"]["f1"],
        split_metrics["test"]["roc_auc"],
        overfit_gap,
        gate_passed,
    )
    return report


if __name__ == "__main__":
    evaluate_champion_model()
