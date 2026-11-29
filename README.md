# Analyse et prévision du parc de la téléphonie mobile au Maroc

Projet de contrôle continu du module **Déploiement d’applications intelligentes (MLOps)**, réalisé à l’EMSI Rabat en 2026–2027.

**Réalisé par** Khouloud Najati et Yasmine Ayat  
**Encadré par** Pr. Hafssa NACIRI

## Objectif

Prévoir le nombre total d’abonnements mobiles au Maroc pour le trimestre suivant à partir des données historiques de l’ANRT. Le projet met en place une chaîne reproductible, de la préparation des données à la consultation des prévisions dans une application web.

## Données

Le projet exploite le fichier `parc_telephonie_mobile.xlsx`, publié par l’ANRT sur le portail Open Data Maroc. La série nettoyée comprend **83 observations trimestrielles**, du **T1-2006 au T3-2026**. Après la création des variables temporelles, **79 observations** sont utilisables pour la modélisation, dont **63 pour l’apprentissage** et **16 pour le test**.

[Source des données — ANRT / Open Data Maroc](https://data.gov.ma/data/dataset/parc-de-la-telephonie-mobile-2006-2022)

## Résultats

| Indicateur | Résultat |
|---|---|
| Méthode retenue pour le déploiement | Prévision naïve |
| MAE en validation chronologique | 1 003,66 milliers d’abonnements |
| MAPE sur le jeu de test | 3,045 % |
| Prévision pour T4-2026 | **61,657 millions d’abonnements** |
| Meilleur candidat AutoML | Ridge, avec `alpha = 0,01` |
| MAPE de Ridge AutoML sur le jeu de test | 2,928 % |

La méthode naïve reprend la valeur du dernier trimestre observé. Elle a été retenue parce qu’elle obtient la plus faible MAE **en validation chronologique**, le critère fixé pour la sélection. Le candidat Ridge issu d’AutoML est conservé dans le registre MLflow pour les comparaisons futures.

## Chaîne MLOps

| Composant | Rôle dans le projet |
|---|---|
| **DVC** | Versionner les données et reproduire les étapes `preparer`, `entrainer`, `automl` et `expliquer`. |
| **MLflow** | Suivre les métriques et enregistrer `parc-mobile-ridge` en version 1 avec l’alias `candidate`. |
| **AutoML et SHAP** | Comparer 30 configurations avec `TimeSeriesSplit` et analyser les contributions des variables aux prévisions de Ridge. |
| **FastAPI** | Exposer la prévision, les données historiques et les métriques. |
| **Streamlit** | Afficher les indicateurs et permettre des simulations de prévision. |
| **Docker Compose** | Lancer l’API et l’interface dans deux conteneurs reliés par un réseau interne. |
| **Kubernetes avec Kind** | Déployer les deux services et tester la mise à l’échelle ainsi que le remplacement automatique d’un pod. |
| **GitHub Actions** | Exécuter le pipeline en intégration continue et publier l’artefact `resultats-mlops`. |

## Démarrage avec Docker Compose

Depuis la racine du dépôt, avec Docker Desktop démarré et les artefacts du pipeline générés, exécuter les commandes suivantes.

```powershell
docker compose up --build -d
docker compose ps
```

| Service | Adresse locale |
|---|---|
| Tableau de bord Streamlit | http://localhost:8502 |
| Documentation Swagger de l’API | http://localhost:8000/docs |
| Vérification de l’état de l’API | http://localhost:8000/health |

Dans Streamlit, ouvrir **Prévision**, sélectionner l’année **2026** et le trimestre **4**, puis cliquer sur **Calculer la prévision** avec les valeurs historiques proposées.

Pour arrêter les services, exécuter `docker compose down`.

## Reproduction du pipeline

Dans l’environnement Python du projet, après avoir installé les dépendances et placé le classeur ANRT dans `data/raw/`, lancer les commandes suivantes.

```powershell
python -m pip install -r requirements.txt
dvc repro
dvc dag
dvc metrics show
```

La commande `dvc repro` exécute les étapes dont les dépendances ou les sorties ont changé. Le fichier `dvc.lock` conserve les empreintes utilisées pour suivre l’état du pipeline.

## Structure du dépôt

| Fichier ou dossier | Contenu |
|---|---|
| `preparer.py` et `analyse.py` | Préparation et analyse exploratoire des données |
| `entrainer.py`, `automl.py` et `expliquer.py` | Entraînement, optimisation et explicabilité |
| `dvc.yaml` et `dvc.lock` | Définition et état du pipeline |
| `api.py` et `app.py` | API FastAPI et interface Streamlit |
| `Dockerfile.api`, `Dockerfile.streamlit` et `docker-compose.yml` | Construction des images et lancement des services |
| `k8s/` | Manifestes de déploiement Kubernetes |
| `.github/workflows/` | Workflow d’intégration continue |

## Limites et perspectives

La solution produit une prévision à un trimestre à partir d’un historique de 83 observations. Les prochaines étapes consistent à tester une référence saisonnière, à calculer des intervalles de prévision et à suivre les erreurs lors des prochaines publications de l’ANRT.
