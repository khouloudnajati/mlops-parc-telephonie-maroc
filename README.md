# Analyse et prévision du parc de la téléphonie mobile au Maroc

Projet de contrôle continu du module **Déploiement d’applications intelligentes (MLOps)**, réalisé à l’EMSI Rabat durant l’année universitaire 2026–2027.

## Objectif

Prévoir le nombre total d’abonnements mobiles au Maroc pour le trimestre suivant à partir des données historiques de l’ANRT. Le projet couvre la préparation des données, l’évaluation des modèles, l’explicabilité et le déploiement d’une application de prévision.

## Données

Le projet exploite le fichier `parc_telephonie_mobile.xlsx`, issu des données de l’ANRT sur le [portail Open Data Maroc](https://data.gov.ma/). La série nettoyée comprend **83 observations trimestrielles**, du T1 2006 au T3 2026.

Après la construction des variables historiques, **79 observations** sont utilisables pour la modélisation. Les **63 premières** servent à l’apprentissage et à la validation chronologique. Les **16 dernières** sont réservées au test.

## Résultats

| Indicateur | Résultat |
|---|---:|
| Modèle utilisé par FastAPI sous Docker Compose | Ridge optimisé (α = 0,01) |
| Dernier parc observé au T3 2026 | 61,657 millions d’abonnements |
| Prévision Ridge pour le T4 2026 | **61,319 millions d’abonnements** |
| MAE de Ridge en validation chronologique | 1 446,35 milliers d’abonnements |
| MAE de Ridge sur le test | 1 693,73 milliers d’abonnements |
| MAPE de Ridge sur le test | 2,928 % |
| Meilleure MAE en validation chronologique | Méthode naïve, 1 003,66 milliers d’abonnements |

La méthode naïve, qui reprend la dernière valeur observée, obtient la plus faible MAE en validation chronologique. Ridge arrive en tête de la recherche AutoML et obtient une MAE légèrement inférieure à celle de la méthode naïve sur le jeu de test. Ridge est le modèle intégré à l’API et vérifié sous Docker Compose.

## Chaîne MLOps

| Composant | Rôle |
|---|---|
| DVC | Versionnement des données et reproduction des étapes `preparer`, `entrainer`, `automl` et `expliquer`. |
| MLflow | Suivi des expériences et enregistrement de `parc-mobile-ridge` en version 1 avec l’alias `candidate`. |
| AutoML | Évaluation de 30 configurations sur 5 découpages chronologiques avec `TimeSeriesSplit`. |
| SHAP | Analyse des contributions des variables aux prévisions de Ridge. |
| FastAPI | Accès aux prévisions, à l’historique et aux métriques. |
| Streamlit | Tableau de bord interactif et simulation de prévisions. |
| Docker Compose | Exécution locale de FastAPI et Streamlit. |
| Kubernetes avec Kind | Tests locaux de mise à l’échelle de l’API et de remplacement automatique d’un pod. |
| GitHub Actions | Exécution du pipeline en intégration continue et publication de l’artefact `resultats-mlops`. |

## Reproduire le pipeline

Depuis la racine du dépôt, dans l’environnement Python du projet, placez le fichier `parc_telephonie_mobile.xlsx` dans `data/raw/`, puis exécutez les commandes suivantes.

```powershell
python -m pip install -r requirements.txt
dvc repro
dvc dag
dvc metrics show
```

La commande `dvc repro` exécute les étapes dont les dépendances ou les sorties ont changé. Le fichier `dvc.lock` conserve les empreintes associées à l’état du pipeline.

## Démarrer l’application

Démarrez Docker Desktop. Après avoir généré les artefacts du pipeline, exécutez les commandes suivantes depuis la racine du dépôt.

```powershell
docker compose up --build -d
docker compose ps
```

| Service | Adresse locale |
|---|---|
| Tableau de bord Streamlit | [localhost:8502](http://localhost:8502) |
| Documentation Swagger | [localhost:8000/docs](http://localhost:8000/docs) |
| Prévision automatique | [localhost:8000/prevision](http://localhost:8000/prevision) |
| État de l’API | [localhost:8000/health](http://localhost:8000/health) |

Dans Streamlit, ouvrez l’onglet **Prévision** pour consulter le résultat automatique ou lancer une simulation. Dans Swagger, `GET /prevision` utilise les quatre derniers trimestres de l’historique et `POST /predict` accepte les valeurs saisies pour une simulation.

Pour arrêter les services, exécutez `docker compose down`.
## Expérimentation complémentaire avec FLAML

FLAML a comparé LightGBM, Random Forest et Extra Trees en validation chronologique. Il a sélectionné Random Forest (`rf`), qui obtient une MAE de 6 124,81 milliers d’abonnements et une MAPE de 10,491 % sur les 16 trimestres de test. Les résultats ont été suivis dans MLflow, dans le run `FLAML_MAE` de l’expérience `Parc_Mobile_FLAML`.

Cette expérience s’exécute localement. L’API FastAPI utilise Ridge optimisé (α = 0,01), dont la MAPE sur le même jeu de test est de 2,928 %.

Après avoir installé les dépendances du projet et exécuté `dvc repro`, lancer l’expérience depuis la racine du dépôt.

```powershell
python -m pip install "flaml[automl]==2.8.0"
python .\automl_flaml.py
```

Le script exporte les métriques dans `reports/flaml_metrics.json`.

## Structure du dépôt

| Fichier ou dossier | Contenu |
|---|---|
| `preparer.py`, `analyse.py` | Préparation et analyse exploratoire des données. |
| `entrainer.py`, `automl.py`, `expliquer.py` | Entraînement, optimisation et explicabilité. |
| `enregistrer_modele.py` | Enregistrement du modèle dans MLflow. |
| `dvc.yaml`, `dvc.lock` | Définition et état du pipeline. |
| `api.py`, `app.py` | API FastAPI et interface Streamlit. |
| `Dockerfile.api`, `Dockerfile.streamlit`, `docker-compose.yml` | Construction des images et lancement des services. |
| `k8s/` | Manifestes Kubernetes. |
| `.github/workflows/` | Workflow d’intégration continue. |

## Limites et perspectives

La série contient 83 trimestres et la prévision porte sur un trimestre à la fois. Les prochaines étapes consistent à comparer Ridge à une référence saisonnière, à calculer un intervalle de prévision et à mesurer les erreurs à chaque nouvelle publication de l’ANRT.
