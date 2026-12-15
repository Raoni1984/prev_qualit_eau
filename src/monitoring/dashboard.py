import html
import json
import logging
import sqlite3
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("dashboard")

METRICS_URL = "http://127.0.0.1:8000/metrics"
DRIFT_REPORT_PATH = Path("reports/drift_report.json")
EVAL_REPORT_PATH = Path("reports/evaluation_report.json")
METRICS_SNAPSHOT_PATH = Path("reports/api_metrics_snapshot.json")
MLFLOW_DB_PATH = Path("mlruns/mlflow.db")
FIGURES_DIR = Path("reports/figures")
OUTPUT_HTML_PATH = Path("reports/dashboard.html")


def parse_prometheus_metrics(metrics_text: str) -> dict[str, float]:
    """Extrait les métriques numériques simples depuis une sortie au format Prometheus."""
    parsed: dict[str, float] = {}
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key, value_str = parts[0], parts[1]
        try:
            parsed[key] = float(value_str)
        except ValueError:
            logger.warning("Valeur non numérique ignorée : %s", line)
    return parsed


def fetch_api_metrics(url: str = METRICS_URL) -> tuple[dict[str, float], str | None]:
    """Récupère les métriques de l'API FastAPI si disponible (sans passer par un proxy local)."""
    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(url, timeout=2.0) as response:
            content = response.read().decode("utf-8")
        return parse_prometheus_metrics(content), None
    except (URLError, TimeoutError, OSError, UnicodeDecodeError) as exc:
        logger.warning("API non jointe (%s) : %s", url, exc)
        return {}, str(exc)


def load_mlflow_model_comparison(db_path: Path = MLFLOW_DB_PATH) -> list[dict]:
    """Charge les métriques comparatives des dernières versions enregistrées dans MLflow."""
    if not db_path.exists():
        return []

    records: dict[int, dict] = {}
    try:
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            alias_rows = cursor.execute(
                "SELECT alias, version FROM registered_model_aliases WHERE name = ?",
                ("modele-qualite-eau",),
            ).fetchall()
            aliases_by_ver: dict[int, list[str]] = {}
            for alias, ver in alias_rows:
                aliases_by_ver.setdefault(int(ver), []).append(alias)

            rows = cursor.execute(
                """
                SELECT mv.version, r.name, m.key, m.value
                FROM model_versions mv
                JOIN runs r ON mv.run_id = r.run_uuid
                JOIN metrics m ON r.run_uuid = m.run_uuid
                WHERE mv.name = ?
                ORDER BY mv.version, m.key
                """,
                ("modele-qualite-eau",),
            ).fetchall()

        for version, run_name, metric_key, metric_val in rows:
            ver = int(version)
            if ver not in records:
                ver_aliases = aliases_by_ver.get(ver, [])
                alias_tag = " " + " ".join(f"@{a}" for a in sorted(ver_aliases)) if ver_aliases else ""
                records[ver] = {
                    "version": ver,
                    "label": f"v{ver} {run_name}{alias_tag}",
                    "accuracy": 0.0,
                    "f1": 0.0,
                    "roc_auc": 0.0,
                }
            if metric_key in ("accuracy", "f1", "roc_auc"):
                records[ver][metric_key] = float(metric_val)
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.warning("Lecture MLflow SQLite ignorée (%s) : %s", db_path, exc)
        return []

    sorted_versions = [records[ver] for ver in sorted(records)]
    # Conserve les 3 dernières versions (campagne d'entraînement courante) pour la lisibilité
    return sorted_versions[-3:] if len(sorted_versions) > 3 else sorted_versions


def generate_api_metrics_chart(
    metrics: dict[str, float],
    output_path: Path,
    source_note: str = "Direct /metrics",
) -> Path:
    """Génère le graphique PNG des métriques d'inférence, erreurs et latence de l'API."""
    req_total = float(metrics.get("api_requests_total", 0.0))
    err_total = float(metrics.get("api_errors_total", 0.0))
    pred_0 = float(metrics.get('model_predictions_total{classe="0"}', 0.0))
    pred_1 = float(metrics.get('model_predictions_total{classe="1"}', 0.0))
    avg_latency = float(metrics.get("api_latency_avg_ms", 0.0))
    p95_latency = float(metrics.get("api_latency_p95_ms", avg_latency))
    success_rate = ((req_total - err_total) / req_total * 100.0) if req_total > 0 else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=160)

    labels = ["Requêtes\ntotales", "Erreurs\nHTTP", "Prédictions\nClasse 0", "Prédictions\nClasse 1"]
    values = [req_total, err_total, pred_0, pred_1]
    colors = ["#2563eb", "#dc2626", "#f59e0b", "#16a34a"]

    bars = ax1.bar(labels, values, color=colors, width=0.55)
    ax1.set_title(f"Volume de requêtes et prédictions ({source_note})", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Nombre d'événements")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_ylim(0, max(values + [1.0]) * 1.25)
    for bar, val in zip(bars, values, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values + [1.0]) * 0.03,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    kpi_labels = ["Latence moyenne (ms)", "Latence P95 (ms)", "Taux de succès HTTP (%)"]
    kpi_values = [avg_latency, p95_latency, success_rate]
    kpi_colors = ["#0284c7", "#6366f1", "#0d9488"]
    bars2 = ax2.barh(kpi_labels, kpi_values, color=kpi_colors, height=0.45)
    ax2.set_title("Performance technique de l'API FastAPI", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Valeur mesurée")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_xlim(0, max(125.0, max(kpi_values) * 1.35))
    for bar, val, unit in zip(bars2, kpi_values, ["ms", "ms", "%"], strict=True):
        ax2.text(
            bar.get_width() + 2.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f} {unit}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Supervision de l'API Qualité de l'Eau (MELCCFP — IQBP_MED >= 60.0)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_psi_drift_chart(drift_data: dict | None, output_path: Path) -> Path:
    """Génère le graphique PNG comparant le PSI par variable entre test réel et dérive simulée."""
    test_feats = (drift_data or {}).get("test_vs_train", {}).get("features", {})
    sim_feats = (drift_data or {}).get("simulated_drift_vs_train", {}).get("features", {})

    variables = list(sim_feats.keys() or test_feats.keys())
    if not variables:
        variables = ["Aucune variable"]
        psi_test = [0.0]
        psi_sim = [0.0]
    else:
        psi_test = [float(test_feats.get(var, {}).get("psi", 0.0)) for var in variables]
        psi_sim = [float(sim_feats.get(var, {}).get("psi", 0.0)) for var in variables]

    fig, ax = plt.subplots(figsize=(12.2, 5.0), dpi=160)
    x_pos = list(range(len(variables)))
    width = 0.36

    bars_test = ax.bar(
        [x - width / 2 for x in x_pos],
        psi_test,
        width=width,
        label="test_vs_train (données réelles >= 2023)",
        color="#2563eb",
    )
    bars_sim = ax.bar(
        [x + width / 2 for x in x_pos],
        psi_sim,
        width=width,
        label="simulated_drift_vs_train (crue + pression agricole)",
        color="#ea580c",
    )

    ax.axhline(0.2, color="#dc2626", linestyle="--", linewidth=1.8, label="Seuil d'alerte PSI = 0.20")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(variables, rotation=25, ha="right", fontsize=8.8)
    ax.set_ylabel("Indice de stabilité de population (PSI)")
    ax.set_title("Détection de Data Drift par variable (PSI)", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(psi_test + psi_sim + [0.4]) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)

    for bar in list(bars_test) + list(bars_sim):
        val = bar.get_height()
        if val > 0.01:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.04,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_mlflow_comparison_chart(
    mlflow_records: list[dict],
    drift_data: dict | None,
    output_path: Path,
) -> Path:
    """Génère le graphique comparatif des modèles MLflow et de l'impact du Data/Concept Drift."""
    if not mlflow_records:
        mlflow_records = [
            {"version": 1, "label": "v1 LogReg (ref)", "accuracy": 0.0, "f1": 0.0, "roc_auc": 0.0}
        ]

    labels = [item["label"] for item in mlflow_records]
    acc = [item["accuracy"] for item in mlflow_records]
    f1 = [item["f1"] for item in mlflow_records]
    auc = [item["roc_auc"] for item in mlflow_records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=160)
    x_pos = list(range(len(labels)))
    w = 0.25

    ax1.bar([x - w for x in x_pos], acc, width=w, label="Accuracy", color="#3b82f6")
    ax1.bar(x_pos, f1, width=w, label="F1-score", color="#10b981")
    ax1.bar([x + w for x in x_pos], auc, width=w, label="ROC-AUC", color="#8b5cf6")

    for offset, vals in [(-w, acc), (0.0, f1), (w, auc)]:
        for x, val in zip(x_pos, vals, strict=True):
            ax1.text(x + offset, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Score (test temporel >= 2023)")
    ax1.set_title("Comparaison des modèles MLflow", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", ncol=3, fontsize=8.5, frameon=True)

    perf = (drift_data or {}).get("model_performance_drift", {})
    if perf.get("available"):
        splits = perf.get("splits", {})
        concept_f1 = float(
            perf.get("simulated_concept_drift", {}).get("metrics", {}).get("f1", 0.0)
        )
        scen_labels = ["Train ref\n(<=2020)", "Test récent\n(>=2023)", "Concept Drift\n(simulé)"]
        f1_vals = [
            float(splits.get("train_ref", {}).get("f1", 0.0)),
            float(splits.get("test_recent", {}).get("f1", 0.0)),
            concept_f1,
        ]
        bar_colors = ["#2563eb", "#10b981", "#dc2626"]
        bars2 = ax2.bar(scen_labels, f1_vals, width=0.48, color=bar_colors)
        ax2.axhline(0.85, color="#f59e0b", linestyle="--", linewidth=1.6, label="Seuil qualité F1 = 0.85")
        ax2.set_ylim(0, 1.18)
        ax2.set_ylabel("F1-score (@champion)")
        ax2.set_title("Data Drift vs Concept / Performance Drift", fontsize=11, fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="lower left", fontsize=8.5)
        for bar, val in zip(bars2, f1_vals, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.02,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    else:
        test_scenario = (drift_data or {}).get("test_vs_train", {})
        sim_scenario = (drift_data or {}).get("simulated_drift_vs_train", {})
        scen_labels = ["Test vs Train", "Lot simulé"]
        drifted_counts = [
            int(test_scenario.get("drifted_features_count", 0)),
            int(sim_scenario.get("drifted_features_count", 0)),
        ]
        ax2.bar(scen_labels, drifted_counts, width=0.4, color=["#2563eb", "#ea580c"])
        ax2.set_ylabel("Variables en dérive")
        ax2.set_title("Impact des scénarios de dérive", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Suivi des modèles MLflow et stabilité des performances en production",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_monitoring_charts(
    metrics: dict[str, float],
    drift_data: dict | None,
    source_note: str = "Direct /metrics",
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Path]:
    """Génère l'ensemble des graphiques PNG utilisés dans le tableau de bord et les rapports."""
    mlflow_records = load_mlflow_model_comparison()
    return {
        "api_metrics": generate_api_metrics_chart(
            metrics, figures_dir / "api_metrics.png", source_note=source_note
        ),
        "psi_drift": generate_psi_drift_chart(drift_data, figures_dir / "psi_drift.png"),
        "mlflow_comparison": generate_mlflow_comparison_chart(
            mlflow_records, drift_data, figures_dir / "mlflow_models_comparison.png"
        ),
    }


def _build_evaluation_html(eval_data: dict | None) -> str:
    """Construit la section HTML des performances du modèle @champion et de l'analyse d'erreurs."""
    if not eval_data:
        return "<p>Rapport <code>reports/evaluation_report.json</code> non généré.</p>"

    splits = eval_data.get("splits", {})
    rows = []
    for split_name in ("train", "val", "test"):
        m = splits.get(split_name)
        if not m:
            continue
        cm = m.get("confusion_matrix", {})
        rows.append(
            f"<tr><td><strong>{html.escape(split_name)}</strong></td>"
            f"<td>{m.get('accuracy')}</td><td>{m.get('precision')}</td>"
            f"<td>{m.get('recall')}</td><td>{m.get('f1')}</td><td>{m.get('roc_auc')}</td>"
            f"<td>TN={cm.get('tn')} / FP={cm.get('fp')} / FN={cm.get('fn')} / TP={cm.get('tp')}</td></tr>"
        )
    overfit = eval_data.get("overfitting_check", {})
    gate = eval_data.get("quality_gate", {})
    err = eval_data.get("error_analysis_test", {})

    return (
        f"<p><strong>Version @champion :</strong> v{html.escape(str(eval_data.get('champion_version', '?')))} "
        f"| <strong>Écart Train-Test F1 :</strong> {overfit.get('train_minus_test_f1')} "
        f"({html.escape(str(overfit.get('status', 'n/a')))}) "
        f"| <strong>Barrière qualité :</strong> {'VALIDÉE' if gate.get('passed') else 'ÉCHOUÉE'}</p>"
        f"<p><strong>Analyse d'erreurs (test) :</strong> {err.get('total_errors')} erreurs sur {err.get('total_samples')} "
        f"(FP={err.get('false_positives_count')}, FN={err.get('false_negatives_count')}, "
        f"zone incertaine [0.4-0.6]={err.get('uncertain_zone_40_60_count')}).</p>"
        "<table border='1' cellpadding='7' cellspacing='0'>"
        "<thead><tr><th>Jeu</th><th>Accuracy</th><th>Precision</th><th>Recall</th>"
        "<th>F1-score</th><th>ROC-AUC</th><th>Matrice de confusion</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def build_html_dashboard(
    metrics: dict[str, float],
    api_err: str | None,
    drift_data: dict | None,
    snapshot_used: bool = False,
    eval_data: dict | None = None,
) -> str:
    """Construit la page HTML de supervision incluant métriques, évaluation, dérive et graphiques."""
    escaped_err = html.escape(api_err) if api_err else ""
    if not metrics and api_err:
        metrics_block = (
            f"<p class='badge-warn'><strong>API non active :</strong> {escaped_err} "
            "(lancez <code>uvicorn src.api.main:app --host 127.0.0.1 --port 8000</code> "
            "pour alimenter les compteurs en direct).</p>"
        )
    else:
        status_banner = (
            "<p class='badge-warn'><strong>Mode instantané local :</strong> "
            f"API hors ligne ({escaped_err}) — affichage des dernières métriques capturées.</p>"
            if snapshot_used and api_err
            else "<p class='badge-ok'><strong>API active :</strong> métriques collectées en direct sur <code>/metrics</code>.</p>"
        )
        metrics_rows = "".join(
            f"<tr><td><code>{html.escape(k)}</code></td><td><strong>{v}</strong></td></tr>"
            for k, v in metrics.items()
        )
        metrics_block = (
            status_banner
            + "<table border='1' cellpadding='8' cellspacing='0'>"
            "<thead><tr><th>Métrique</th><th>Valeur</th></tr></thead>"
            f"<tbody>{metrics_rows}</tbody></table>"
        )

    eval_block = _build_evaluation_html(eval_data)

    if not drift_data:
        drift_block = (
            "<p>Rapport <code>reports/drift_report.json</code> introuvable. "
            "Exécutez <code>python -m src.monitoring.drift</code>.</p>"
        )
    else:
        sections = []
        for scenario_name in ("test_vs_train", "simulated_drift_vs_train"):
            payload = drift_data.get(scenario_name)
            if not payload:
                continue
            impact = payload.get("impact_analysis", {})
            feat_dict = payload.get("features", {})
            rows = [
                {
                    "Variable": col,
                    "Moyenne réf.": st.get("ref_mean"),
                    "Moyenne courante": st.get("cur_mean"),
                    "PSI": st.get("psi"),
                    "KS p-value": st.get("ks_pvalue"),
                    "Dérive (PSI >= 0.2)": st.get("drift_detected"),
                }
                for col, st in feat_dict.items()
            ]
            df_table = pd.DataFrame(rows)
            table_html = (
                df_table.to_html(index=False, border=1)
                if not df_table.empty
                else "<p>Aucune variable.</p>"
            )
            sections.append(
                f"<h3>Scénario : <code>{html.escape(scenario_name)}</code></h3>"
                f"<p><strong>Variables en dérive :</strong> {html.escape(str(payload.get('drifted_features', [])))} "
                f"| <strong>Sévérité :</strong> {html.escape(str(impact.get('severity', 'n/a')))} "
                f"| <strong>PSI max :</strong> {impact.get('max_psi', 0.0)}</p>"
                f"<p><strong>Conséquences :</strong> {html.escape(str(impact.get('consequences', '')))}</p>"
                f"<p><strong>Action corrective :</strong> {html.escape(str(impact.get('corrective_action', '')))}</p>"
                f"{table_html}"
            )

        perf_drift = drift_data.get("model_performance_drift", {})
        if perf_drift.get("available"):
            concept = perf_drift.get("simulated_concept_drift", {})
            sections.append(
                "<h3>Dérive de performance et Concept Drift</h3>"
                f"<p><strong>Baisse F1 récent vs train :</strong> {perf_drift.get('recent_f1_drop_vs_train')} "
                f"| <strong>Performance Drift réel :</strong> {perf_drift.get('recent_performance_drift_detected')}</p>"
                f"<p><strong>Concept Drift simulé :</strong> F1 = {concept.get('metrics', {}).get('f1')} "
                f"(baisse = {concept.get('f1_drop_vs_train')}, dérive détectée = {concept.get('performance_drift_detected')})</p>"
                f"<p>{html.escape(str(perf_drift.get('interpretation', '')))}</p>"
            )

        drift_block = "\n".join(sections)

    charts_block = """
  <h2>4. Visualisations graphiques (PNG locaux)</h2>
  <div class="charts-grid">
    <div class="chart-card">
      <h3>Métriques et latence de l'API</h3>
      <img src="figures/api_metrics.png" alt="Graphique des métriques API" />
    </div>
    <div class="chart-card">
      <h3>Indice PSI par variable et seuil 0.20</h3>
      <img src="figures/psi_drift.png" alt="Graphique du PSI par variable" />
    </div>
    <div class="chart-card">
      <h3>Comparatif MLflow et stabilité des performances</h3>
      <img src="figures/mlflow_models_comparison.png" alt="Comparatif des modèles MLflow" />
    </div>
    <div class="chart-card">
      <h3>Matrice de confusion et courbe ROC (@champion)</h3>
      <img src="figures/model_evaluation.png" alt="Évaluation du modèle champion" />
    </div>
  </div>
"""

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <title>Supervision MLOps — Qualité de l'Eau</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; line-height: 1.5; color: #1f2937; }}
    code {{ background: #f4f4f4; padding: 2px 5px; border-radius: 4px; }}
    table {{ margin-top: 10px; margin-bottom: 18px; border-collapse: collapse; }}
    th {{ background: #eaeaea; }}
    .badge-ok {{ background: #ecfdf5; border-left: 4px solid #10b981; padding: 8px 12px; }}
    .badge-warn {{ background: #fffbeb; border-left: 4px solid #f59e0b; padding: 8px 12px; }}
    .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; margin-top: 14px; }}
    .chart-card {{ border: 1px solid #d1d5db; border-radius: 8px; padding: 14px; background: #ffffff; }}
    .chart-card img {{ max-width: 100%; height: auto; display: block; }}
  </style>
</head>
<body>
  <h1>Supervision MLOps — Qualité de l'Eau (MELCCFP)</h1>
  <h2>1. Métriques techniques et de prédiction (API /metrics)</h2>
  {metrics_block}
  <h2>2. Performance du modèle @champion et analyse d'erreurs</h2>
  {eval_block}
  <h2>3. Dérive des données et des performances (Data / Concept / Performance Drift)</h2>
  {drift_block}
  {charts_block}
</body>
</html>
"""


def main() -> None:
    """Génère les graphiques PNG et le tableau de bord HTML à partir des métriques, de l'évaluation et du drift."""
    metrics, api_err = fetch_api_metrics()
    snapshot_used = False

    if metrics:
        METRICS_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_SNAPSHOT_PATH.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        source_note = "Direct /metrics"
    elif METRICS_SNAPSHOT_PATH.exists():
        metrics = json.loads(METRICS_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        snapshot_used = True
        source_note = "Instantané /metrics"
    else:
        source_note = "API hors ligne"

    drift_data = (
        json.loads(DRIFT_REPORT_PATH.read_text(encoding="utf-8"))
        if DRIFT_REPORT_PATH.exists()
        else None
    )
    eval_data = (
        json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        if EVAL_REPORT_PATH.exists()
        else None
    )

    generate_monitoring_charts(metrics, drift_data, source_note=source_note)
    html_content = build_html_dashboard(
        metrics, api_err, drift_data, snapshot_used=snapshot_used, eval_data=eval_data
    )
    OUTPUT_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML_PATH.write_text(html_content, encoding="utf-8")
    logger.info("Tableau de bord et graphiques générés dans %s", OUTPUT_HTML_PATH)


if __name__ == "__main__":
    main()
