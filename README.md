Ce projet vise à mettre en place un pipeline MLOps reproductible pour évaluer la qualité des eaux de surface au Canada à partir de données publiques ouvertes. L'objectif est d'automatiser la préparation des données, l'entraînement et le suivi des modèles, le déploiement via une API conteneurisée, la surveillance continue ainsi que la détection de la dérive des données.

# Qualité de l'Eau au Québec — Laboratoire MLOps

Projet académique d'expérimentation et de mise en production (MLOps) portant sur la prédiction d'un indicateur de qualité de l'eau à partir des données ouvertes de surveillance des stations au Québec (`stations_p.csv`).

## Prérequis, installation et configuration

* **Langage** : Python `>= 3.12`[cite: 6, 9].
* **Installation** :

```bash
python -m venv .venv
source .venv/bin/activate   # ou .venv\Scripts\activate sous Windows
pip install --upgrade pip
pip install -r requirements.txt
```

* **Configuration** : vérifier la présence des données brutes (`stations_p.csv`) et du suivi MLflow local (`sqlite:///mlruns/mlflow.db`). Aucun secret ou identifiant sensible n'est stocké dans le dépôt[cite: 8, 10].

## Documentation détaillée des sources de données

* **Organisme et source** : Ministère de l'Environnement, de la Lutte contre les changements climatiques, de la Faune et des Parcs (MELCCFP) via Données Québec — *Suivi de la qualité de l'eau du fleuve et des rivières* (`stations_p.csv`)[cite: 2].
* **Liens de référence** :
  * Données Québec : `https://www.donneesquebec.ca/recherche/fr/dataset/suivi-physicochimique-des-rivieres-et-du-fleuve`
  * Méthodologie IQBP (MELCCFP) : `https://www.environnement.gouv.qc.ca/eau/eco_aqua/suivi_mil-aqua/indice-qualite-bacteriologique-physicochimique.htm`
  * Atlas de l'eau : `https://www.environnement.gouv.qc.ca/eau/atlas/index.htm`
* **Format, structure et volumes** : fichier CSV tabulaire regroupant des stations et mesures physicochimiques/bactériologiques ainsi que l'indice `IQBP_MED`[cite: 2].
* **Fréquence, accès et licence** : jeu de données public ouvert consultable en ligne selon les conditions d'utilisation de Données Québec / Gouvernement du Québec[cite: 2].
* **Limites et justification** : valeurs manquantes selon les campagnes et stations, nécessitant filtrage et imputation contrôlée ; choisi pour sa pertinence environnementale au Québec et sa disponibilité publique[cite: 2, 3].

## Étapes de démonstration

1. **Préparation et entraînement** : exécuter la préparation des données et l'entraînement des modèles avec journalisation dans MLflow (`modele-qualite-eau` et alias `champion`)[cite: 3, 8].
2. **Tests automatisés** : lancer `bash run_tests.sh` pour vérifier le pipeline et les points de terminaison de l'API[cite: 4, 8].
3. **API et Docker** : démarrer le service conteneurisé et tester `/sante`, `/predire` et `/recharger`[cite: 4, 8].
4. **Détection de *Data Drift* et *rollback*** : exécuter `src/monitoring/drift.py` pour comparer la référence et une simulation de dérive, puis démontrer la réattribution de l'alias `champion` et le rechargement du modèle[cite: 4, 5, 8].

> **Note de démarche (approche itérative)** : Ce dépôt a été développé de manière incrémentale dans un cadre académique. L'objectif prioritaire a été de valider de bout en bout un pipeline fonctionnel (préparation sans *data leakage*, suivi MLflow, API FastAPI, tests automatisés, conteneurisation Docker et suivi de *data drift*) avant d'enrichir les expérimentations de modèles et les analyses de dérive.

## 1. Architecture du projet

```text
├── data/
│   ├── raw/                  # Données brutes (stations_p.csv, compléments optionnels)
│   └── processed/            # Jeux train.csv et test.csv nettoyés et imputés
├── mlruns/                   # Suivi d'expériences et registre local (SQLite + artefacts)
├── reports/                  # Rapports générés (ex. : drift_report.json)
├── src/
│   ├── preprocessing/        # Préparation des données et séparation train/test
│   ├── training/             # Entraînement, évaluation et gestion de l'alias @champion
│   ├── api/                  # Service d'inférence FastAPI (/sante, /predire, /recharger)
│   └── monitoring/           # Détection de data drift (PSI et statistiques descriptives)
├── tests/                    # Tests unitaires et d'API (pytest)
├── Dockerfile                # Conteneurisation de l'API
└── run_tests.sh              # Script d'exécution des tests
```

## 2. Données et prétraitement

* **Source principale** : `stations_p.csv` (suivi des stations et campagnes d'échantillonnage au Québec). Les fichiers complémentaires (`ad_s.csv`, `Water-Qual-Eau-Sites-National.csv`) n'ont pas été fusionnés afin de garder un pipeline simple, rapide et reproductible.
* **Variable cible (`target`)** : définie de façon binaire à partir de l'indice `IQBP_MED >= 60.0` (`1` si conforme au seuil retenu, `0` sinon), sur les observations disposant d'une valeur `IQBP_MED` renseignée.
* **Prévention du *data leakage*** : la séparation `train` / `test` (`test_size=0.2`, stratifiée) est effectuée avant l'imputation par la médiane, calculée uniquement sur `train` puis appliquée à `train` et `test` (en complément des étapes d'imputation/mise à l'échelle intégrées aux *pipelines* `scikit-learn`).

## 3. Entraînement, MLflow et gestion du `@champion`

Les expériences sont enregistrées dans MLflow (`sqlite:///mlruns/mlflow.db`) sous l'expérience `qualite_eau_mlops` et le modèle enregistré `modele-qualite-eau`.

* **Modèles comparés** : modèles de classification supervisée (`scikit-learn`, ex. : régression logistique et forêt aléatoire), évalués notamment sur *Accuracy*, *F1-score* et *ROC-AUC*.
* **Alias `champion`** : l'alias `champion` identifie la version du modèle sélectionnée pour servir les prédictions. Il peut être réassigné à tout moment (via l'interface MLflow ou via `MlflowClient.set_registered_model_alias`) lors de nouvelles campagnes d'entraînement ou d'expérimentation.

### Démonstration de *rollback*

1. **Version A (référence validée)** : entraîner une version performante et lui associer l'alias `champion`.
2. **Version B (itération alternative / dégradée)** : enregistrer une nouvelle version et pointer temporairement `champion` vers celle-ci pour observer le changement de comportement.
3. **Retour arrière (*rollback*)** : réattribuer l'alias `champion` à la version validée (Version A) puis appeler `POST /recharger` (ou redémarrer le conteneur) afin que l'API recharge le modèle de référence sans perte de traçabilité.

## 4. API FastAPI et tests

L'API expose principalement :

* `GET /sante` : vérifie l'état du service et le chargement du modèle.
* `POST /predire` : valide les variables d'entrée (avec Pydantic) et retourne la classe prédite, l'indicateur de seuil et la probabilité associée.
* `POST /recharger` : recharge le modèle associé à l'alias `champion` depuis MLflow.

### Exécution des tests

```bash
bash run_tests.sh
```

## 5. Conteneurisation Docker

Construction et lancement du service d'inférence :

```bash
docker build -t qualite-eau-api .
docker run -d --name qualite-eau -p 8000:8000 qualite-eau-api
```

## 6. Suivi de *Data Drift*

Le module `src/monitoring/drift.py` compare la distribution des variables numériques entre `train.csv` (référence) et des données courantes (`test.csv` ou un lot simulé avec décalage de distribution sur certaines variables comme `NH3_MED_MGL` et `CF_MED_UFC`), en calculant un indicateur PSI (*Population Stability Index*) et des statistiques descriptives enregistrées dans `reports/drift_report.json`.

```bash
python -m src.monitoring.drift
```

## 7. Limites et pistes d'amélioration

* **Limites actuelles** : périmètre volontairement restreint à un sous-ensemble de variables numériques et à un seuil binaire simplifié (`IQBP_MED >= 60.0`) pour valider rapidement l'ensemble du cycle MLOps.
* **Prochaines étapes** : tester d'autres familles de modèles et pondérations de classes (`class_weight`), affiner les règles métier et enrichir le suivi de dérive avec des seuils d'alerte et des déclencheurs de réentraînement.

## Sources de données

* **Jeu de données ouvert (Données Québec / MELCCFP)** : *Suivi de la qualité de l'eau du fleuve et des rivières* — `https://www.donneesquebec.ca/recherche/fr/dataset/suivi-physicochimique-des-rivieres-et-du-fleuve`
* **Référence méthodologique (IQBP)** : *Indice de qualité bactériologique et physicochimique (MELCCFP)* — `https://www.environnement.gouv.qc.ca/eau/eco_aqua/suivi_mil-aqua/indice-qualite-bacteriologique-physicochimique.htm`
* **Portail cartographique** : *Atlas de l'eau (Gouvernement du Québec)* — `https://www.environnement.gouv.qc.ca/eau/atlas/index.htm`