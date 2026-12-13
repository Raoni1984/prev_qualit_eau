# Rapport technique MLOps — Prédiction de la qualité de l'eau (MELCCFP)

**Projet de fin d'études (Cégep)**  
**Auteur :** Raoni Souza Cunha  
**Environnement :** Python 3.12+ · FastAPI · MLflow · scikit-learn · Prometheus · Docker · GitHub Actions  

---

## 1. Contexte et objectif métier (MELCCFP)

Ce projet met en œuvre une chaîne MLOps reproductible pour prédire la conformité de la qualité des eaux de surface au Québec à partir des données ouvertes du **Ministère de l'Environnement, de la Lutte contre les changements climatiques, de la Faune et des Parcs (MELCCFP)** diffusées sur Données Québec.

* **Jeux de données sources (`data/raw/`) :**
  * `IQBP_csv/stations_p.csv` : campagnes physicochimiques et bactériologiques par station (12 979 lignes, dont 9 444 observations avec `IQBP_MED` renseigné).
  * `IQBP_csv/ad_s.csv` : descripteurs hydrographiques et d'occupation du sol par aire de drainage (1 640 lignes : `SUPERF_QC_KM2`, `SUPERF_TOT_KM2`, `PC_FORET`, `PC_AGRICOLE`, `PC_ANTHROPIQUE`, `PC_AQUATIQUE`, etc.).
  * `Water-Qual-Eau-Sites-National.csv` : référentiel complémentaire de sites (395 lignes).
* **Règle de décision cible :** classification binaire basée sur l'Indice de qualité bactériologique et physicochimique médian **`IQBP_MED >= 60.0`** (`1` = qualité satisfaisante/conforme au seuil retenu, `0` = qualité dégradée).

---

## 2. Architecture et pipeline reproductible

L'architecture consolide chaque étape du cycle de vie MLOps dans des modules dédiés :

```text
├── configs/
│   ├── config.yaml               # Paramètres de configuration
│   └── prometheus.yml            # Cible de scraping Prometheus (port 8000, /metrics)
├── data/
│   ├── raw/                      # Données ouvertes MELCCFP
│   └── processed/                # raw_clean.csv, train.csv (7 468 lignes), test.csv (1 867 lignes)
├── mlruns/                       # Registre MLflow SQLite (mlflow.db) et artefacts
├── reports/
│   ├── drift_report.json         # Rapport structuré de dérive (PSI et sévérité)
│   ├── dashboard.html            # Tableau de bord local autonome
│   └── figures/                  # Graphiques PNG générés par matplotlib
├── scripts/
│   ├── run_demo_check.py         # Scénario de vérification bout-en-bout de l'API
│   └── build_presentation.py     # Générateur reproductible du support PowerPoint (.pptx)
├── src/
│   ├── ingestion/ingest.py       # Agrégation des CSV bruts vers raw_clean.csv (15 014 × 116)
│   ├── preprocessing/preprocess.py # Nettoyage, cible IQBP_MED >= 60.0, split stratifié sans leakage
│   ├── training/train.py         # Entraînement, évaluation MLflow et promotion @champion
│   ├── api/main.py               # Service FastAPI (/sante, /predire, /recharger, /metrics)
│   └── monitoring/               # drift.py (PSI) et dashboard.py (HTML + PNG)
└── tests/                        # Suites unitaires et d'intégration (pytest + coverage)
```

### 2.1 Prétraitement sans *data leakage* (`src/preprocessing/preprocess.py`)

Pour empêcher toute fuite statistique du jeu de test vers l'entraînement :
1. La cible binaire (`IQBP_MED >= 60.0`) est construite avant la séparation.
2. Le découpage stratifié `train_test_split(..., test_size=0.2, random_state=42, stratify=target)` est appliqué **en premier** (`7 468` lignes d'entraînement, `1 867` lignes de test, proportion de classe `1` égale à `55,58 %`).
3. La fonction `impute_with_train_medians` calcule les médianes **uniquement** sur `train_df` (avec repli à `0.0` si une colonne est entièrement manquante dans la sélection), puis les applique sur `train_df` et `test_df`. Ce comportement est vérifié par le test unitaire `test_impute_with_train_medians_no_data_leakage`.

### 2.2 Entraînement et registre MLflow (`src/training/train.py`)

Deux *pipelines* `scikit-learn` sont entraînés et comparés sous l'expérience MLflow `qualite_eau_mlops` (`sqlite:///mlruns/mlflow.db`) et enregistrés sous le modèle `modele-qualite-eau` :
* `baseline_log_reg` : `SimpleImputer(strategy="median")` → `StandardScaler()` → `LogisticRegression(max_iter=1000)`.
* `rf_classifier` : `SimpleImputer(strategy="median")` → `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`.

Chaque exécution journalise `accuracy`, `f1` et `roc_auc`. Le script identifie le meilleur F1-score et assigne automatiquement l'alias **`@champion`** via `MlflowClient.set_registered_model_alias`.

---

## 3. Qualité logicielle, tests et CI GitHub Actions

* **Analyse statique (`ruff`) :** `ruff check .` contrôle le respect des conventions Python sur l'ensemble du dépôt. Aucune clause générique `except Exception:` n'est tolérée ; toutes les captures ciblent des exceptions explicites (`MlflowException`, `URLError`, `sqlite3.Error`, `ValueError`, etc.).
* **Tests et couverture (`pytest` + `coverage`) :**
  * `tests/test_api.py` : validation des routes `/sante`, `/predire` (code 200, incrémentation des compteurs `classe="0"` et `classe="1"`, erreur `422` Pydantic, erreur `503` sans modèle) et `/recharger` (erreur `500`).
  * `tests/test_drift.py` : validation de `compute_psi` (séries identiques et séries constantes à `0.0`), `simulate_drifted_batch`, `analyse_drift_impact`, `evaluate_drift`, `parse_prometheus_metrics` et `build_html_dashboard`.
  * `tests/test_pipeline.py` : validation de l'absence de *data leakage* et de la gestion des valeurs manquantes.
* **Intégration continue (`.github/workflows/ci.yml`) :** à chaque `push` ou `pull_request` sur `main`/`master`, GitHub Actions exécute `ruff check .`, la préparation des données (`preprocess.py`), l'entraînement (`train.py`), `coverage run -m pytest` + `coverage report -m`, puis valide le déploiement par la construction de l'image Docker (`docker build -t qualite-eau-api:ci .`).

---

## 4. API FastAPI, observabilité Prometheus et tableau de bord local

### 4.1 Endpoints exposés (`src/api/main.py`)

| Méthode & Route | Rôle | Détails clés |
| :--- | :--- | :--- |
| `GET /sante` | Sonde de disponibilité | Retourne `status`, `model_uri` et `model_loaded` |
| `POST /predire` | Inférence temps réel | Valide `WaterSampleInput` (Pydantic), prédit `0`/`1` et incrémente `model_predictions_total` |
| `POST /recharger` | Mise à jour à chaud | Recharge `models:/modele-qualite-eau@champion` sans redémarrer l'API |
| `GET /metrics` | Export Prometheus | Expose compteurs HTTP, erreurs, latence moyenne et prédictions par classe |

### 4.2 Métriques mesurées en environnement local réel

Lors de l'exécution de validation en direct (MLflow + Uvicorn + `scripts/run_demo_check.py`), l'API a répondu `200 OK` sur `/sante` (`model_loaded: true`) et sur les requêtes valides `POST /predire`, tout en rejetant les entrées hors bornes avec un code `422` :

* `api_requests_total` : **13**
* `api_errors_total` : **1** (requête invalide volontaire pour valider la télémétrie d'erreur)
* `api_latency_avg_ms` : **15,56 ms**
* `model_predictions_total{classe="0"}` : **0**
* `model_predictions_total{classe="1"}` : **6**

La configuration `configs/prometheus.yml` pointe vers `host.docker.internal:8000/metrics` avec un `scrape_interval: 5s`. En l'absence d'instance Grafana active, `src/monitoring/dashboard.py` consolide ces métriques, les tableaux de dérive et trois graphiques PNG haute résolution dans `reports/dashboard.html`.

![Métriques de l'API FastAPI](../reports/figures/api_metrics.png)

---

## 5. Détection de dérive des données (`src/monitoring/drift.py`)

Le module `src/monitoring/drift.py` calcule le **Population Stability Index (PSI)** entre l'ensemble de référence (`train.csv`) et deux scénarios :

1. **`test_vs_train` (données réelles) :** aucune variable en dérive (`PSI = 0,0000`, sévérité `aucune`).
2. **`simulated_drift_vs_train` (lot perturbé) :** injection d'une variation continue (`np.linspace(1.0, 50.0)`) sur 4 variables (`SUPERF_QC_KM2`, `PC_FORET`, `PC_AGRICOLE`, `PC_ANTHROPIQUE`), déclenchant **`PSI = 1,0000 >= 0,20`** sur ces 4 variables (sévérité `elevee`).

![Indice PSI par variable et seuil 0.20](../reports/figures/psi_drift.png)

---

## 6. Analyse critique

### 6.1 Limites des *features* numériques à `0.0` dans `train.csv` / `test.csv` et cas limites

L'inspection détaillée de `data/processed/raw_clean.csv` met en évidence une limite structurante du pipeline actuel :

* **Origine du problème :** `src/ingestion/ingest.py` concatène verticalement (`pd.concat`) trois fichiers aux schémas distincts sans effectuer de jointure relationnelle sur l'identifiant de station. Les 6 premières colonnes numériques retenues automatiquement par `num_df.columns[:6]` dans `src/preprocessing/preprocess.py` (`SUPERF_QC_KM2`, `SUPERF_TOT_KM2`, `PC_FORET`, `PC_AGRICOLE`, `PC_ANTHROPIQUE`, `PC_AQUATIQUE`) proviennent exclusivement de `ad_s.csv` (1 640 lignes sans `IQBP_MED`).
* **Conséquence sur l'imputation :** les 9 335 lignes issues de `stations_p.csv` qui possèdent `IQBP_MED` n'ont aucune valeur renseignée pour ces 6 descripteurs géographiques (`100 % NaN`). La fonction `impute_with_train_medians` bascule alors vers la valeur de repli **`0.0`**, rendant toutes les *features* de `train.csv` et `test.csv` constantes (`moyenne = 0.0`, `écart-type = 0.0`).
* **Impact sur les performances MLflow :** alors que les versions historiques `v1` (`baseline_log_reg`, `F1 = 0,9245`, `ROC-AUC = 0,9687`) et `v2` (`rf_classifier`, `F1 = 0,9649`, `ROC-AUC = 0,9940`) entraînées sur les variables physicochimiques (`NH3_MED_MGL`, `CHLA_MED_UGL`, `CF_MED_UFC`, `MES_MED_MGL`, `PTOT_MED_MGL`, `LATITUDE`, `LONGITUDE`) discriminaient fortement la qualité de l'eau, les versions consolidées `v5` (`@champion`) et `v6` prédisent systématiquement la classe majoritaire (`1`), plafonnant à `Accuracy = 0,5560`, `F1 = 0,7146` et `ROC-AUC = 0,5000`.
* **Cas limite du calcul PSI :** sur une distribution de référence constante à `0.0`, les quantiles s'effondrent en un unique point (`len(edges) < 2`). `compute_psi` contourne cette division dégénérée en mesurant la proportion d'observations s'écartant de la constante de référence (`shifted_share`), ce qui évite les divisions par zéro tout en détectant une dérive franche (`PSI = 1.0`).

![Comparaison des versions MLflow et impact de la dérive](../reports/figures/mlflow_models_comparison.png)

### 6.2 Distinction entre *Data Drift*, *Concept Drift* et *Model Performance Drift*

| Type de dérive | Définition formelle | Exemple dans ce projet (MELCCFP) | Indicateur de détection |
| :--- | :--- | :--- | :--- |
| **Data Drift** | Modification de la distribution des entrées $P(X)$ sans changement de la règle métier | Hausse marquée de `PC_AGRICOLE` ou de `NH3_MED_MGL` lors de crues printanières | PSI $\ge 0,20$ dans `drift.py` (sans étiquette terrain) |
| **Concept Drift** | Modification de la relation conditionnelle $P(Y \mid X)$ entre entrées et cible | Révision réglementaire du calcul de l'IQBP ou apparition d'un polluant non modélisé | Baisse de corrélation *features*–cible après retour terrain |
| **Model Performance Drift** | Dégradation mesurable des métriques de prédiction du modèle en production | Chute du `F1-score` ou du rappel de la classe `0` (eaux dégradées non détectées) | Évaluation périodique sur données labellisées récentes |

### 6.3 Procédures opérationnelles de *rollback* et de réentraînement

1. **Procédure de *rollback* contrôlé (retour arrière à chaud) :**
   * Identifier dans MLflow la dernière version validée (ex. version `v2` pour l'ancien schéma physicochimique, ou version `v3`/`v5` pour le schéma consolidé actuel).
   * Réassigner l'alias `@champion` via l'interface MLflow ou en Python :  
     `client.set_registered_model_alias("modele-qualite-eau", "champion", "<version_cible>")`
   * Appeler `POST /recharger` sur l'API FastAPI : `load_champion_model()` recharge immédiatement la version ciblée sans interruption de service, à condition que le contrat de schéma Pydantic (`WaterSampleInput`) soit aligné avec `model.feature_names_in_`.
2. **Procédure de réentraînement correctif :**
   * Corriger `ingest.py` / `preprocess.py` pour effectuer une **jointure par identifiant de station** entre `stations_p.csv` et `ad_s.csv`, ou sélectionner explicitement les variables physicochimiques mesurées (`NH3_MED_MGL`, `CHLA_MED_UGL`, `CF_MED_UFC`, `MES_MED_MGL`, `PTOT_MED_MGL`, `LATITUDE`, `LONGITUDE`).
   * Aligner `WaterSampleInput` dans `src/api/main.py` sur le nouveau contrat de données.
   * Exécuter `preprocess.py`, `train.py`, la suite `pytest`, puis promouvoir le modèle si ses métriques (`F1`, `ROC-AUC`) dépassent le modèle sortant.

---

## 7. Recommandations et prochaines étapes

1. **Rétablir les variables physicochimiques ou joindre `ad_s.csv` sur l'ID de station** afin de retrouver un pouvoir prédictif réel (`ROC-AUC > 0,95`).
2. **Ajouter une alerte automatisée** dans la CI ou un ordonnanceur périodique lorsque `drifted_features_count > 0` dans `reports/drift_report.json`.
3. **Déployer Prometheus + Grafana via `docker-compose.yml`** pour exploiter en continu `configs/prometheus.yml` en environnement de préproduction.
