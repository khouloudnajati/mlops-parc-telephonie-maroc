from pathlib import Path
import json

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="API de prévision du parc mobile au Maroc",
    description="Projet MLOps - Données ANRT",
    version="1.0.0"
)


# 2. Chargement du modèle et des données

bundle = joblib.load(
    BASE_DIR / "models/automl_model.joblib"
)

modele = bundle["modele"]
nom_modele = bundle["nom"]
features = bundle["features"]

df = pd.read_csv(
    BASE_DIR / "data/processed/parc_mobile.csv"
)

with open(
    BASE_DIR / "reports/automl_metrics.json",
    encoding="utf-8"
) as fichier:
    metrics = json.load(fichier)

# 3. Schéma des données d'entrée

class PredictionInput(BaseModel):

    annee: int = Field(ge=2006, le=2100)
    trimestre: int = Field(ge=1, le=4)

    lag_1: float = Field(gt=0)
    lag_2: float = Field(gt=0)
    lag_3: float = Field(gt=0)
    lag_4: float = Field(gt=0)


# 4. Route principale

@app.get("/")
def accueil():

    return {
        "application": "Prévision du parc mobile au Maroc",
        "source": "ANRT - Open Data Maroc",
        "version": "1.0.0",
        "modele": nom_modele
    }


# 5. Vérification de la disponibilité

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "modele": nom_modele
    }


# 6. Informations sur le modèle

@app.get("/model")
def informations_modele():

    return {
        "modele": nom_modele,
        "variables": features,
        "frequence": "Trimestrielle",
        "horizon": "Un trimestre",
        "unite": "Milliers d'abonnements"
    }


# 7. Performances du modèle

@app.get("/metrics")
def afficher_metriques():

    return metrics


# 8. Historique des données

@app.get("/historique")
def historique():

    return df[
        ["Période (à fin)", "parc_total"]
    ].to_dict(orient="records")


# 9. Prévision personnalisée

@app.post("/predict")
def predict(data: PredictionInput):

    try:

        observation = pd.DataFrame([{

            "temps": data.annee * 4 + data.trimestre,

            "trimestre": data.trimestre,

            "lag_1": data.lag_1,

            "lag_2": data.lag_2,

            "lag_3": data.lag_3,

            "lag_4": data.lag_4,

            "moyenne_4": (
                data.lag_1 +
                data.lag_2 +
                data.lag_3 +
                data.lag_4
            ) / 4,

            "croissance_precedente":
                data.lag_1 / data.lag_2 - 1

        }])

        observation = observation[features].astype(float)

        if nom_modele == "Naif":

            prediction = data.lag_1

        else:

            prediction = float(
                modele.predict(observation)[0]
            )

        return {
            "periode": f"T{data.trimestre}-{data.annee}",
            "modele": nom_modele,
            "parc_milliers": round(prediction, 3),
            "parc_millions": round(prediction / 1000, 3)
        }

    except Exception as erreur:

        raise HTTPException(
            status_code=500,
            detail=str(erreur)
        )


# 10. Prévision automatique du prochain trimestre
@app.get("/prevision")
def prevision_automatique():
    historique = df[["Période (à fin)", "parc_total"]].copy()
    periodes = historique["Période (à fin)"].str.strip().str.extract(
        r"^T([1-4])-(\d{4})$"
    )
    historique["trimestre"] = pd.to_numeric(periodes[0])
    historique["annee"] = pd.to_numeric(periodes[1])
    derniers = historique.dropna(
        subset=["annee", "trimestre", "parc_total"]
    ).sort_values(["annee", "trimestre"]).tail(4)

    if len(derniers) < 4:
        raise HTTPException(
            status_code=500,
            detail="Il faut quatre observations pour calculer la prévision."
        )

    dernier = derniers.iloc[-1]
    annee = int(dernier["annee"])
    trimestre = int(dernier["trimestre"])

    if trimestre == 4:
        annee += 1
        trimestre = 1
    else:
        trimestre += 1

    lag_1, lag_2, lag_3, lag_4 = derniers["parc_total"].iloc[::-1].tolist()
    return predict(PredictionInput(
        annee=annee,
        trimestre=trimestre,
        lag_1=lag_1,
        lag_2=lag_2,
        lag_3=lag_3,
        lag_4=lag_4,
    ))