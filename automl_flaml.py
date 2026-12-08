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
mlflow.set_experiment("Parc_Mobile_FLAML")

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


# 5. Recherche FLAML et evaluation
from flaml import AutoML

with mlflow.start_run(run_name="FLAML_MAE"):
    automl = AutoML()
    automl.fit(
        X_train=X_train,
        y_train=y_train,
        task="regression",
        metric="mae",
        eval_method="cv",
        split_type=cv,
        estimator_list=["lgbm", "rf", "extra_tree"],
        time_budget=60,
        max_iter=30,
        verbose=0,
        mlflow_logging=False,
        seed=42,
        n_jobs=1,
    )

    predictions = automl.predict(X_test)
    metriques = {
        "MAE_CV": float(automl.best_loss),
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "MAPE": float(mean_absolute_percentage_error(y_test, predictions) * 100),
    }

    mlflow.log_param("modele", automl.best_estimator)
    mlflow.log_param("configuration", str(automl.best_config))
    mlflow.log_metrics(metriques)

    resultats = {"modele": automl.best_estimator, **metriques}
    rapport = REPORTS / "flaml_metrics.json"
    rapport.write_text(json.dumps(resultats, indent=4), encoding="utf-8")
    mlflow.log_artifact(str(rapport))

    print("\n===== RESULTATS FLAML =====")
    print(json.dumps(resultats, indent=4))
