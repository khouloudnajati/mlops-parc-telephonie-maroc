from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    TimeSeriesSplit,
    RandomizedSearchCV
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

# 1. Configuration

REPORTS = Path("reports")
MODELS = Path("models")

REPORTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Parc_Mobile_AutoML")

# 2. Chargement des données

df = pd.read_csv("data/processed/parc_mobile.csv")

df["annee"] = df["Période (à fin)"].str.extract(
    r"(\d{4})"
).astype(int)

df["trimestre"] = df["Période (à fin)"].str.extract(
    r"T([1-4])"
).astype(int)

df = df.sort_values(
    ["annee", "trimestre"]
).reset_index(drop=True)

# 3. Variables explicatives

df["temps"] = df["annee"] * 4 + df["trimestre"]

for i in range(1, 5):
    df[f"lag_{i}"] = df["parc_total"].shift(i)

df["moyenne_4"] = (
    df["parc_total"].shift(1).rolling(4).mean()
)

df["croissance_precedente"] = (
    df["parc_total"].pct_change().shift(1)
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

# 4. Séparation chronologique

limite = int(len(df_ml) * 0.8)

X_train = X.iloc[:limite]
X_test = X.iloc[limite:]

y_train = y.iloc[:limite]
y_test = y.iloc[limite:]

cv = TimeSeriesSplit(n_splits=5)

print("Entraînement :", len(X_train))
print("Test :", len(X_test))

# 5. Espace de recherche automatique

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

parametres = [

    {
        "model": [Ridge()],
        "model__alpha": [
            0.01, 0.1, 1, 10, 100, 1000
        ]
    },

    {
        "model": [
            RandomForestRegressor(random_state=42)
        ],
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [2, 3, 5, 8],
        "model__min_samples_leaf": [1, 2, 4]
    },

    {
        "model": [
            GradientBoostingRegressor(random_state=42)
        ],
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [1, 2, 3],
        "model__learning_rate": [0.01, 0.05, 0.1]
    }
]

# 6. Recherche automatique

recherche = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parametres,
    n_iter=30,
    scoring="neg_mean_absolute_error",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    refit=True
)

with mlflow.start_run(run_name="AutoML_Optimisation"):

    print("\nRecherche automatique en cours...")

    recherche.fit(X_train, y_train)

    meilleur_modele = recherche.best_estimator_

    nom_modele = type(
        meilleur_modele.named_steps["model"]
    ).__name__

    print("\nMeilleur modèle AutoML :", nom_modele)

    print("\nMeilleurs paramètres :")
    print(recherche.best_params_)

    # 7. Evaluation

    predictions = meilleur_modele.predict(X_test)

    mae_cv = float(-recherche.best_score_)

    mae = float(
        mean_absolute_error(y_test, predictions)
    )

    rmse = float(
        np.sqrt(mean_squared_error(y_test, predictions))
    )

    mape = float(
        mean_absolute_percentage_error(
            y_test, predictions
        ) * 100
    )

    metriques = {
        "MAE_CV": mae_cv,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }

    print("\n===== RESULTATS AUTOML =====")

    for nom, valeur in metriques.items():
        print(f"{nom} : {valeur:.3f}")

    # 8. Suivi MLflow

    mlflow.log_param("modele", nom_modele)
    mlflow.log_param("nombre_iterations", 30)
    mlflow.log_param("validation", "TimeSeriesSplit")

    mlflow.log_params({
        cle: str(valeur)
        for cle, valeur in recherche.best_params_.items()
    })

    mlflow.log_metrics(metriques)

    # 9. Export des essais AutoML

    resultats = pd.DataFrame(recherche.cv_results_)

    resultats.to_csv(
        REPORTS / "automl_resultats.csv",
        index=False
    )

    # 10. Comparaison avec le modèle initial

    with open(
        REPORTS / "metrics.json",
        encoding="utf-8"
    ) as fichier:
        reference = json.load(fichier)

    mae_reference = float(reference["MAE_CV"])

    amelioration = (
        (mae_reference - mae_cv)
        / mae_reference
    ) * 100

    candidat_retenu = mae_cv < mae_reference

    comparaison = {
        "modele_reference": reference["Modele"],
        "modele_automl": nom_modele,
        "MAE_CV_reference": mae_reference,
        "MAE_CV_automl": mae_cv,
        "amelioration_pct": amelioration,
        "automl_retenu": bool(candidat_retenu)
    }

    print("\n===== COMPARAISON =====")
    print("MAE référence :", round(mae_reference, 3))
    print("MAE AutoML :", round(mae_cv, 3))
    print("Amélioration (%) :", round(amelioration, 3))

    # 11. Réentraînement sur toutes les données

    meilleur_modele.fit(X, y)

    joblib.dump(
        {
            "nom": nom_modele,
            "modele": meilleur_modele,
            "features": FEATURES
        },
        MODELS / "automl_model.joblib"
    )

    # 12. Sauvegarde des résultats

    with open(
        REPORTS / "automl_metrics.json",
        "w",
        encoding="utf-8"
    ) as fichier:

        json.dump(
            {
                "modele": nom_modele,
                **metriques
            },
            fichier,
            indent=4
        )

    with open(
        REPORTS / "automl_comparaison.json",
        "w",
        encoding="utf-8"
    ) as fichier:

        json.dump(
            comparaison,
            fichier,
            indent=4
        )

    mlflow.log_artifact(
        "reports/automl_resultats.csv"
    )

    mlflow.log_artifact(
        "reports/automl_metrics.json"
    )

    mlflow.log_artifact(
        "reports/automl_comparaison.json"
    )

    mlflow.log_artifact(
        "models/automl_model.joblib"
    )

    # 13. Décision finale

    if candidat_retenu:
        print("\nAutoML améliore le modèle initial.")
    else:
        print("\nLe modèle initial reste le meilleur.")

print("\nAutoML terminé avec succès.")