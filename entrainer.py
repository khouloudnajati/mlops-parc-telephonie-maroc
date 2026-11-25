from pathlib import Path
import json

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone


# ==================================================
# 1. Configuration
# ==================================================

SOURCE = Path("data/processed/parc_mobile.csv")
MODELS = Path("models")
REPORTS = Path("reports")
FIGURES = REPORTS / "figures"

for dossier in [MODELS, REPORTS, FIGURES]:
    dossier.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Parc_Mobile_Maroc")

# Types utilisés par les modèles à arbres entraînés localement
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


# ==================================================
# 2. Chargement des données
# ==================================================

df = pd.read_csv(SOURCE)

df["annee"] = df["Période (à fin)"].str.extract(
    r"(\d{4})"
).astype(int)

df["trimestre"] = df["Période (à fin)"].str.extract(
    r"T([1-4])"
).astype(int)

df = df.sort_values(
    ["annee", "trimestre"]
).reset_index(drop=True)

print("Nombre total d'observations :", len(df))


# ==================================================
# 3. Création des variables explicatives
# ==================================================

df["temps"] = df["annee"] * 4 + df["trimestre"]

df["lag_1"] = df["parc_total"].shift(1)
df["lag_2"] = df["parc_total"].shift(2)
df["lag_3"] = df["parc_total"].shift(3)
df["lag_4"] = df["parc_total"].shift(4)

df["moyenne_4"] = (
    df["parc_total"]
    .shift(1)
    .rolling(4)
    .mean()
)

df["croissance_precedente"] = (
    df["parc_total"]
    .pct_change()
    .shift(1)
)

FEATURES = [
    "temps",
    "trimestre",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "moyenne_4",
    "croissance_precedente"
]

TARGET = "parc_total"

df_ml = df.dropna(
    subset=FEATURES + [TARGET]
).reset_index(drop=True)

X = df_ml[FEATURES].astype(float)
y = df_ml[TARGET].astype(float)

print("Observations disponibles pour le ML :", len(df_ml))


# ==================================================
# 4. Séparation chronologique 80 % / 20 %
# ==================================================

limite = int(len(df_ml) * 0.8)

X_train = X.iloc[:limite]
X_test = X.iloc[limite:]

y_train = y.iloc[:limite]
y_test = y.iloc[limite:]

print("\nEntraînement :", len(X_train))
print("Test :", len(X_test))

print(
    "Début du test :",
    df_ml.iloc[limite]["Période (à fin)"]
)

cv = TimeSeriesSplit(n_splits=5)


# ==================================================
# 5. Définition des modèles
# ==================================================

modeles = {
    "Linear Regression": LinearRegression(),

    "Ridge": Ridge(
        alpha=1.0
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        random_state=42
    )
}


# ==================================================
# 6. Fonction d'évaluation
# ==================================================

def evaluer(y_reel, y_pred):

    return {
        "MAE": float(
            mean_absolute_error(y_reel, y_pred)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_reel, y_pred)
            )
        ),

        "MAPE": float(
            mean_absolute_percentage_error(
                y_reel,
                y_pred
            ) * 100
        )
    }


resultats = []
predictions = {}


# ==================================================
# 7. Modèle naïf
# ==================================================

with mlflow.start_run(run_name="Naif"):

    scores_cv = []

    for train_idx, val_idx in cv.split(X_train):

        X_val = X_train.iloc[val_idx]
        y_val = y_train.iloc[val_idx]

        scores_cv.append(
            mean_absolute_error(
                y_val,
                X_val["lag_1"]
            )
        )

    pred_naive = X_test["lag_1"].to_numpy()

    metriques_naives = {
        "MAE_CV": float(np.mean(scores_cv)),
        **evaluer(y_test, pred_naive)
    }

    resultats.append({
        "Modele": "Naif",
        **metriques_naives
    })

    predictions["Naif"] = pred_naive

    mlflow.log_params({
        "modele": "Naif",
        "horizon": 1,
        "observations_train": len(X_train),
        "observations_test": len(X_test),
        "n_splits": 5
    })

    mlflow.log_metrics(metriques_naives)

    print("\nExpérience MLflow enregistrée : Naif")


# ==================================================
# 8. Entraînement et suivi MLflow
# ==================================================

for nom, modele in modeles.items():

    print("\nEntraînement :", nom)

    with mlflow.start_run(run_name=nom):

        scores_cv = []

        mlflow.log_params({
            "modele": nom,
            "observations_train": len(X_train),
            "observations_test": len(X_test),
            "validation": "TimeSeriesSplit",
            "n_splits": 5,
            "horizon": 1
        })

        mlflow.log_params(modele.get_params())

        # Validation croisée chronologique
        for train_idx, val_idx in cv.split(X_train):

            modele_cv = clone(modele)

            modele_cv.fit(
                X_train.iloc[train_idx],
                y_train.iloc[train_idx]
            )

            pred_val = modele_cv.predict(
                X_train.iloc[val_idx]
            )

            scores_cv.append(
                mean_absolute_error(
                    y_train.iloc[val_idx],
                    pred_val
                )
            )

        # Entraînement sur les données d'apprentissage
        modele.fit(X_train, y_train)

        # Prédiction sur les données de test
        y_pred = modele.predict(X_test)

        predictions[nom] = y_pred

        metriques = {
            "MAE_CV": float(np.mean(scores_cv)),
            **evaluer(y_test, y_pred)
        }

        mlflow.log_metrics(metriques)

        # Configuration spécifique aux modèles à arbres
        options = {}

        if isinstance(
            modele,
            (RandomForestRegressor, GradientBoostingRegressor)
        ):
            options["skops_trusted_types"] = TRUSTED_TYPES

        # Sauvegarde MLflow
        mlflow.sklearn.log_model(
            sk_model=modele,
            name="model",
            input_example=X_train.head(3),
            **options
        )

        resultats.append({
            "Modele": nom,
            **metriques
        })

        print("Expérience MLflow enregistrée :", nom)


# ==================================================
# 9. Comparaison des modèles
# ==================================================

df_resultats = pd.DataFrame(resultats)

df_resultats = df_resultats.sort_values(
    "MAE_CV"
).reset_index(drop=True)

print("\n===== COMPARAISON DES MODELES =====")

print(
    df_resultats.round(3).to_string(index=False)
)

df_resultats.to_csv(
    REPORTS / "comparaison_modeles.csv",
    index=False
)


# ==================================================
# 10. Sélection du meilleur modèle
# ==================================================

meilleur_nom = df_resultats.iloc[0]["Modele"]

meilleures_metriques = (
    df_resultats.iloc[0].to_dict()
)

print("\nMeilleur modèle :", meilleur_nom)

print(
    "MAE de validation :",
    round(meilleures_metriques["MAE_CV"], 2)
)

print(
    "MAE sur le test :",
    round(meilleures_metriques["MAE"], 2)
)

print(
    "RMSE sur le test :",
    round(meilleures_metriques["RMSE"], 2)
)

print(
    "MAPE sur le test :",
    round(meilleures_metriques["MAPE"], 2),
    "%"
)


# ==================================================
# 11. Graphique de comparaison
# ==================================================

plt.figure(figsize=(10, 6))

plt.bar(
    df_resultats["Modele"],
    df_resultats["MAE_CV"],
    color="royalblue"
)

plt.title("Comparaison des modèles en validation croisée")
plt.ylabel("MAE (milliers d'abonnements)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    FIGURES / "07_comparaison_modeles.png",
    dpi=300
)

plt.close()


# ==================================================
# 12. Graphique des valeurs réelles et prédites
# ==================================================

periodes_test = (
    df_ml.iloc[limite:]["Période (à fin)"]
)

plt.figure(figsize=(12, 6))

plt.plot(
    periodes_test,
    y_test,
    marker="o",
    label="Valeurs réelles"
)

plt.plot(
    periodes_test,
    predictions[meilleur_nom],
    marker="s",
    linestyle="--",
    label="Valeurs prédites"
)

plt.title(
    f"Valeurs réelles et prédites - {meilleur_nom}"
)

plt.ylabel("Abonnements (milliers)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "08_reel_prediction.png",
    dpi=300
)

plt.close()


# ==================================================
# 13. Réentraînement du meilleur modèle
# ==================================================

meilleur_modele = None

if meilleur_nom != "Naif":

    meilleur_modele = clone(
        modeles[meilleur_nom]
    )

    meilleur_modele.fit(X, y)


# ==================================================
# 14. Préparation du prochain trimestre
# ==================================================

derniere_annee = int(df.iloc[-1]["annee"])
dernier_trimestre = int(df.iloc[-1]["trimestre"])

if dernier_trimestre == 4:

    prochaine_annee = derniere_annee + 1
    prochain_trimestre = 1

else:

    prochaine_annee = derniere_annee
    prochain_trimestre = dernier_trimestre + 1

historique = df["parc_total"]

prochaine_observation = pd.DataFrame([{

    "temps": prochaine_annee * 4 + prochain_trimestre,

    "trimestre": prochain_trimestre,

    "lag_1": historique.iloc[-1],

    "lag_2": historique.iloc[-2],

    "lag_3": historique.iloc[-3],

    "lag_4": historique.iloc[-4],

    "moyenne_4": historique.tail(4).mean(),

    "croissance_precedente":
        historique.iloc[-1] / historique.iloc[-2] - 1

}])

prochaine_observation = prochaine_observation[
    FEATURES
].astype(float)


# ==================================================
# 15. Prévision du prochain trimestre
# ==================================================

if meilleur_nom == "Naif":

    prevision = float(historique.iloc[-1])

else:

    prevision = float(
        meilleur_modele.predict(
            prochaine_observation
        )[0]
    )

periode_future = (
    f"T{prochain_trimestre}-{prochaine_annee}"
)

print("\n===== PREVISION FINALE =====")

print("Période :", periode_future)
print("Modèle :", meilleur_nom)

print(
    "Parc mobile prévu :",
    round(prevision / 1000, 3),
    "millions d'abonnements"
)


# ==================================================
# 16. Sauvegarde du modèle
# ==================================================

joblib.dump(
    {
        "nom": meilleur_nom,
        "modele": meilleur_modele,
        "features": FEATURES
    },
    MODELS / "best_model.joblib"
)

print("\nModèle sauvegardé avec succès.")


# ==================================================
# 17. Sauvegarde des métriques
# ==================================================

with open(
    REPORTS / "metrics.json",
    "w",
    encoding="utf-8"
) as fichier:

    json.dump(
        meilleures_metriques,
        fichier,
        indent=4,
        ensure_ascii=False
    )


# ==================================================
# 18. Sauvegarde de la prévision
# ==================================================

with open(
    REPORTS / "prevision.json",
    "w",
    encoding="utf-8"
) as fichier:

    json.dump(
        {
            "periode": periode_future,
            "modele": meilleur_nom,
            "parc_milliers": prevision,
            "parc_millions": prevision / 1000
        },
        fichier,
        indent=4,
        ensure_ascii=False
    )

# Sauvegarde des prédictions de test
pd.DataFrame({
    "periode": periodes_test.to_numpy(),
    "valeur_reelle": y_test.to_numpy(),
    "valeur_predite": predictions[meilleur_nom]
}).to_csv(
    REPORTS / "predictions_test.csv",
    index=False
)


# ==================================================
# 19. MLflow Model Registry
# ==================================================

with mlflow.start_run(
    run_name="Meilleur_Modele_Final"
):

    mlflow.log_params({
        "modele": meilleur_nom,
        "periode_prevision": periode_future,
        "observations_finales": len(X),
        "critere_selection": "MAE_CV"
    })

    mlflow.log_metrics({
        "MAE_CV": float(meilleures_metriques["MAE_CV"]),
        "MAE": float(meilleures_metriques["MAE"]),
        "RMSE": float(meilleures_metriques["RMSE"]),
        "MAPE": float(meilleures_metriques["MAPE"])
    })

    mlflow.log_artifact(
        "reports/comparaison_modeles.csv"
    )

    mlflow.log_artifact(
        "reports/metrics.json"
    )

    mlflow.log_artifact(
        "reports/prevision.json"
    )

    mlflow.log_artifact(
        "reports/predictions_test.csv"
    )

    mlflow.log_artifact(
        "models/best_model.joblib"
    )

    mlflow.log_artifact(
        "reports/figures/07_comparaison_modeles.png"
    )

    mlflow.log_artifact(
        "reports/figures/08_reel_prediction.png"
    )

    if meilleur_nom != "Naif":

        options = {}

        if isinstance(
            meilleur_modele,
            (RandomForestRegressor, GradientBoostingRegressor)
        ):
            options["skops_trusted_types"] = TRUSTED_TYPES

        mlflow.sklearn.log_model(
            sk_model=meilleur_modele,
            name="model",
            registered_model_name="parc-mobile-maroc",
            input_example=X.head(3),
            **options
        )

        print(
            "\nModèle enregistré dans le Model Registry."
        )

    else:

        print(
            "\nLa méthode naïve est sélectionnée."
        )


# ==================================================
# 20. Fin du programme
# ==================================================

print("\n========================================")
print("ENTRAINEMENT TERMINE AVEC SUCCES")
print("MEILLEUR MODELE :", meilleur_nom)
print("PREVISION :", periode_future)
print("RESULTATS :", REPORTS)
print("========================================")