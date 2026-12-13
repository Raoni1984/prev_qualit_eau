import logging
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("presentation")

FIGURES_DIR = Path("reports/figures")
OUTPUT_PPTX_PATH = Path("reports/presentation_mlops.pptx")

# Palette visuelle sobre et contrastée pour la présentation MLOps
NAVY = RGBColor(15, 23, 42)
BLUE = RGBColor(37, 99, 235)
TEAL = RGBColor(13, 148, 136)
AMBER = RGBColor(217, 119, 6)
RED = RGBColor(220, 38, 38)
SLATE = RGBColor(51, 65, 85)
LIGHT_BG = RGBColor(248, 250, 252)
BORDER = RGBColor(203, 213, 225)
WHITE = RGBColor(255, 255, 255)


def add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    """Ajoute un bandeau d'en-tête homogène et un numéro de diapositive."""
    banner = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05)
    )
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()

    title_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(11.4), Inches(0.5))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    sub_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.62), Inches(11.4), Inches(0.32))
    stf = sub_box.text_frame
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.size = Pt(12.5)
    sp.font.color.rgb = RGBColor(191, 219, 254)

    num_box = slide.shapes.add_textbox(Inches(12.1), Inches(0.32), Inches(0.8), Inches(0.4))
    np_tf = num_box.text_frame
    np_p = np_tf.paragraphs[0]
    np_p.text = f"{page_num}/8"
    np_p.alignment = PP_ALIGN.RIGHT
    np_p.font.size = Pt(13)
    np_p.font.bold = True
    np_p.font.color.rgb = RGBColor(148, 163, 184)


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent: RGBColor = BLUE,
) -> None:
    """Dessine une carte structurée avec barre d'accentuation et puces lisibles."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.28)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p_title = tf.paragraphs[0]
    p_title.text = title
    p_title.font.size = Pt(15)
    p_title.font.bold = True
    p_title.font.color.rgb = NAVY
    p_title.space_after = Pt(8)

    for item in bullets:
        p = tf.add_paragraph()
        p.text = f"• {item}"
        p.font.size = Pt(12.5)
        p.font.color.rgb = SLATE
        p.space_after = Pt(5)


def add_picture_if_exists(
    slide,
    image_path: Path,
    left: float,
    top: float,
    width: float,
) -> None:
    """Insère une image PNG en préservant son ratio d'aspect natif."""
    if not image_path.exists():
        raise FileNotFoundError(f"Graphique introuvable pour la présentation : {image_path}")
    slide.shapes.add_picture(str(image_path), Inches(left), Inches(top), width=Inches(width))


def build_presentation(output_path: Path = OUTPUT_PPTX_PATH) -> Path:
    """Génère le diaporama complet du projet MLOps au format PowerPoint (.pptx)."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Diapositive 1 : Page de titre
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5)
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_band = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.65), Inches(13.333), Inches(0.1)
    )
    accent_band.fill.solid()
    accent_band.fill.fore_color.rgb = TEAL
    accent_band.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.5), Inches(3.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p1 = tf1.paragraphs[0]
    p1.text = "Système MLOps — Qualité de l'Eau au Québec"
    p1.font.size = Pt(40)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.space_after = Pt(16)

    p2 = tf1.add_paragraph()
    p2.text = "Prédiction binaire du seuil MELCCFP (IQBP_MED >= 60.0) : pipeline reproductible, registre MLflow, API FastAPI, supervision Prometheus et détection de dérive"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(191, 219, 254)
    p2.space_after = Pt(24)

    p3 = tf1.add_paragraph()
    p3.text = "Projet de fin d'études (Cégep) · Raoni Souza Cunha · Python 3.12+"
    p3.font.size = Pt(16)
    p3.font.bold = True
    p3.font.color.rgb = RGBColor(110, 231, 183)

    tb1_footer = s1.shapes.add_textbox(Inches(0.9), Inches(6.0), Inches(11.5), Inches(0.8))
    pf = tb1_footer.text_frame.paragraphs[0]
    pf.text = "Stack : scikit-learn · MLflow (SQLite) · FastAPI · Pydantic · Prometheus · pytest / coverage / ruff · Docker · GitHub Actions"
    pf.font.size = Pt(13)
    pf.font.color.rgb = RGBColor(203, 213, 225)

    # Diapositive 2 : Contexte métier et architecture
    s2 = prs.slides.add_slide(blank_layout)
    add_header(
        s2,
        "1. Contexte MELCCFP et architecture du pipeline",
        "Données ouvertes du Québec, règle IQBP_MED >= 60.0 et flux sans fuite de données",
        2,
    )
    add_card(
        s2,
        0.55,
        1.35,
        6.0,
        2.75,
        "Données et problématique métier",
        [
            "Source : Données Québec / MELCCFP (stations_p.csv, ad_s.csv, Sites-National.csv).",
            "Agrégation dans data/processed/raw_clean.csv : 15 014 lignes × 116 colonnes.",
            "Cible binaire : IQBP_MED >= 60.0 (9 444 observations renseignées, 9 335 retenues).",
            "Répartition : 7 468 lignes (train) et 1 867 lignes (test), soit 55,58 % de classe 1.",
        ],
        accent=BLUE,
    )
    add_card(
        s2,
        6.78,
        1.35,
        6.0,
        2.75,
        "Prétraitement sans data leakage (preprocess.py)",
        [
            "Séparation stratifiée 80/20 (random_state=42) effectuée avant toute imputation.",
            "impute_with_train_medians calcule la médiane uniquement sur train.csv.",
            "Aucune valeur manquante dans train.csv ni test.csv après préparation.",
            "Garantie vérifiée par test unitaire (test_impute_with_train_medians_no_data_leakage).",
        ],
        accent=TEAL,
    )
    add_card(
        s2,
        0.55,
        4.35,
        12.23,
        2.7,
        "Chaîne MLOps consolidée de bout en bout",
        [
            "Ingestion & Préparation : src/ingestion/ingest.py -> src/preprocessing/preprocess.py -> data/processed/{train,test}.csv.",
            "Entraînement & Registre : src/training/train.py -> mlruns/mlflow.db (modèle modele-qualite-eau, alias @champion).",
            "Inférence & Observabilité : src/api/main.py (FastAPI + /metrics) + configs/prometheus.yml (scrape 5s).",
            "Supervision locale : src/monitoring/drift.py (PSI) -> reports/drift_report.json -> src/monitoring/dashboard.py (HTML + PNG).",
        ],
        accent=NAVY,
    )

    # Diapositive 3 : Entraînement MLflow, tests et CI/CD
    s3 = prs.slides.add_slide(blank_layout)
    add_header(
        s3,
        "2. Modélisation MLflow, qualité logicielle et CI/CD",
        "Suivi des expériences, tests automatisés (pytest / coverage / ruff) et pipeline GitHub Actions",
        3,
    )
    add_card(
        s3,
        0.55,
        1.35,
        6.0,
        5.65,
        "Expérimentation et registre MLflow",
        [
            "Tracking SQLite local : sqlite:///mlruns/mlflow.db (expérience qualite_eau_mlops).",
            "Candidat 1 : baseline_log_reg (SimpleImputer + StandardScaler + LogisticRegression).",
            "Candidat 2 : rf_classifier (SimpleImputer + RandomForestClassifier, 100 arbres).",
            "Métriques journalisées : accuracy, f1, roc_auc.",
            "Promotion automatique de l'alias @champion sur le meilleur F1-score (version v5 active).",
            "Rechargement dynamique via POST /recharger sans redémarrer le service.",
        ],
        accent=BLUE,
    )
    add_card(
        s3,
        6.78,
        1.35,
        6.0,
        5.65,
        "Qualité du code, tests et intégration continue",
        [
            "Ruff (ruff check .) : contrôle statique strict, aucun except Exception générique.",
            "Tests unitaires et API (14 tests pytest) : pipeline, schémas 422, 503, compteurs /metrics, PSI.",
            "Couverture mesurée par coverage run -m pytest et coverage report -m.",
            "CI GitHub Actions (.github/workflows/ci.yml) : ruff -> preprocess -> train -> coverage/pytest -> docker build.",
            "Conteneurisation prête pour la mise en production via Dockerfile (Python 3.14-slim, port 8000).",
        ],
        accent=TEAL,
    )

    # Diapositive 4 : API FastAPI et métriques Prometheus
    s4 = prs.slides.add_slide(blank_layout)
    add_header(
        s4,
        "3. Service FastAPI et observabilité Prometheus",
        "Validation Pydantic, compteurs de prédiction model_predictions_total et mesures réelles en direct",
        4,
    )
    add_card(
        s4,
        0.55,
        1.35,
        4.35,
        5.65,
        "API FastAPI & Prometheus",
        [
            "GET /sante : HTTP 200, model_loaded = true.",
            "POST /predire : valide les 6 variables (WaterSampleInput) et incrémente model_predictions_total.",
            "POST /recharger : bascule sur @champion.",
            "GET /metrics : format Prometheus (configs/prometheus.yml, 5s).",
            "Test réel : 13 requêtes, 1 erreur 422 contrôlée, 6 prédictions classe 1, latence moyenne 15,56 ms.",
        ],
        accent=BLUE,
    )
    add_picture_if_exists(s4, FIGURES_DIR / "api_metrics.png", 5.05, 2.25, 7.8)

    # Diapositive 5 : Détection de dérive (PSI)
    s5 = prs.slides.add_slide(blank_layout)
    add_header(
        s5,
        "4. Détection de Data Drift (PSI) et tableau de bord",
        "Comparaison test_vs_train vs simulated_drift_vs_train avec seuil d'alerte PSI >= 0.20",
        5,
    )
    add_picture_if_exists(s5, FIGURES_DIR / "psi_drift.png", 0.55, 1.95, 8.15)
    add_card(
        s5,
        8.9,
        1.35,
        3.9,
        5.65,
        "Résultats du monitoring",
        [
            "test_vs_train : 0 variable en dérive, PSI max = 0.00 (sévérité : aucune).",
            "Lot simulé : 4 variables en dérive (SUPERF_QC_KM2, PC_FORET, PC_AGRICOLE, PC_ANTHROPIQUE).",
            "PSI mesuré = 1.00 (>= 0.20), sévérité : elevee.",
            "Action recommandée : audit des données sources et réévaluation/réentraînement.",
            "Restitution locale autonome dans reports/dashboard.html.",
        ],
        accent=AMBER,
    )

    # Diapositive 6 : Analyse critique — features à 0.0
    s6 = prs.slides.add_slide(blank_layout)
    add_header(
        s6,
        "5. Analyse critique : limite des variables à 0.0",
        "Diagnostic de l'imputation constante et comparaison historique des modèles dans MLflow",
        6,
    )
    add_picture_if_exists(s6, FIGURES_DIR / "mlflow_models_comparison.png", 0.55, 2.2, 7.95)
    add_card(
        s6,
        8.7,
        1.4,
        4.1,
        5.55,
        "Constat et cas limites",
        [
            "ingest.py empile ad_s.csv et stations_p.csv sans jointure sur l'ID de station.",
            "preprocess.py retient num_df.columns[:6] (ad_s.csv), vides sur les lignes IQBP_MED.",
            "L'imputation à 0.0 fige train.csv et test.csv : ROC-AUC = 0.50 (v5/v6) contre 0.99 (v2 physicochimie).",
            "Cas limite PSI : compute_psi gère une référence constante à 0.0 via shifted_share.",
        ],
        accent=RED,
    )

    # Diapositive 7 : Data Drift vs Concept Drift vs Performance Drift + Rollback
    s7 = prs.slides.add_slide(blank_layout)
    add_header(
        s7,
        "6. Types de dérive, rollback et réentraînement",
        "Cadre décisionnel pour maintenir la fiabilité du modèle en production",
        7,
    )
    add_card(
        s7,
        0.55,
        1.35,
        12.23,
        2.5,
        "Distinction Data Drift vs Concept Drift vs Model Performance Drift",
        [
            "Data Drift P(X) : décalage statistique des entrées (ex. crue, hausse agricole) — détecté par PSI >= 0.20 sans vérité terrain.",
            "Concept Drift P(Y|X) : changement de la relation entre variables et conformité IQBP_MED >= 60.0 (règles ou milieu modifiés).",
            "Model Performance Drift : baisse mesurée d'Accuracy / F1 / ROC-AUC une fois les mesures réelles de laboratoire collectées.",
        ],
        accent=BLUE,
    )
    add_card(
        s7,
        0.55,
        4.1,
        5.95,
        2.95,
        "Procédure de rollback contrôlé",
        [
            "1. Identifier la version stable antérieure dans MLflow.",
            "2. Réattribuer l'alias @champion via set_registered_model_alias.",
            "3. Appeler POST /recharger sur l'API FastAPI (zéro coupure).",
            "4. Vérifier /sante et /metrics après bascule.",
        ],
        accent=AMBER,
    )
    add_card(
        s7,
        6.83,
        4.1,
        5.95,
        2.95,
        "Procédure de réentraînement correctif",
        [
            "1. Joindre stations_p.csv et ad_s.csv (ou retenir la physicochimie).",
            "2. Aligner WaterSampleInput dans src/api/main.py.",
            "3. Relancer preprocess.py, train.py et la suite pytest.",
            "4. Promouvoir la nouvelle version @champion si AUC/F1 progressent.",
        ],
        accent=TEAL,
    )

    # Diapositive 8 : Synthèse et démonstration
    s8 = prs.slides.add_slide(blank_layout)
    add_header(
        s8,
        "7. Synthèse des livrables et démonstration",
        "Environnement vérifié, artefacts générés sur disque et prêt pour l'enregistrement vidéo",
        8,
    )
    add_card(
        s8,
        0.55,
        1.45,
        6.0,
        5.4,
        "Livrables consolidés et vérifiés",
        [
            "API FastAPI corrigée (src/api/main.py) : compteurs classe 0 et 1 opérationnels.",
            "Graphiques PNG générés (reports/figures/*.png) et intégrés partout.",
            "Tableau de bord local : reports/dashboard.html.",
            "Rapport de dérive : reports/drift_report.json.",
            "Rapport technique : docs/rapport_technique.md.",
            "Présentation PowerPoint : reports/presentation_mlops.pptx.",
        ],
        accent=TEAL,
    )
    add_card(
        s8,
        6.78,
        1.45,
        6.0,
        5.4,
        "Séquence conseillée pour la vidéo",
        [
            "1. Montrer le pipeline CI (.github/workflows/ci.yml) et pytest / ruff.",
            "2. Lancer MLflow UI (port 5000) pour montrer les versions et @champion.",
            "3. Démarrer uvicorn src.api.main:app (port 8000) et exécuter scripts/run_demo_check.py.",
            "4. Ouvrir /sante, /metrics et reports/dashboard.html dans le navigateur.",
            "5. Conclure avec l'analyse critique (features à 0.0) et le rollback @champion.",
        ],
        accent=BLUE,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    logger.info("Présentation PowerPoint générée dans %s", output_path)
    return output_path


if __name__ == "__main__":
    build_presentation()
