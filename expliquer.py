from pathlib import Path
import json

import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import mlflow

# Configuration
FIGURES = Path("reports/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

# Chargement du modèle AutoML
bundle = joblib.load("models/automl_model.joblib")

modele = bundle["modele"]
features = bundle["features"]

# Chargement et préparation des données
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

df["temps"] = df["annee"] * 4 + df["trimestre"]

for i in range(1, 5):
    df[f"lag_{i}"] = df["parc_total"].shift(i)

df["moyenne_4"] = (
    df["parc_total"].shift(1).rolling(4).mean()
)

df["croissance_precedente"] = (
    df["parc_total"].pct_change().shift(1)
)

df_ml = df.dropna(subset=features)

X = df_ml[features].astype(float)

limite = int(len(X) * 0.8)

X_train = X.iloc[:limite]
X_test = X.iloc[limite:]

# Calcul des valeurs SHAP
explainer = shap.Explainer(
    modele.predict,
    X_train,
    algorithm="permutation",
    seed=42
)

shap_values = explainer(X_test)

# Importance globale
shap.plots.bar(shap_values, show=False)

plt.tight_layout()

plt.savefig(
    FIGURES / "09_shap_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Distribution des contributions
shap.plots.beeswarm(shap_values, show=False)

plt.savefig(
    FIGURES / "10_shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Explication de la dernière observation
shap.plots.waterfall(
    shap_values[-1],
    show=False
)

plt.savefig(
    FIGURES / "11_shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Importance moyenne des variables
importance = pd.DataFrame({
    "variable": features,
    "importance_shap":
        abs(shap_values.values).mean(axis=0)
}).sort_values(
    "importance_shap",
    ascending=False
)

print("\nImportance des variables :")
print(importance.to_string(index=False))

importance.to_csv(
    "reports/importance_variables.csv",
    index=False
)

# Audit de la sélection
with open(
    "reports/automl_comparaison.json",
    encoding="utf-8"
) as fichier:
    comparaison = json.load(fichier)

audit = {
    "source": "ANRT - Open Data Maroc",
    "nombre_observations": len(df),
    "frequence": "Trimestrielle",
    "variable_cible": "parc_total",
    "horizon": "Un trimestre",
    "validation": "TimeSeriesSplit",
    "critere_selection": "MAE_CV",
    "meilleur_modele_en_validation": (
        comparaison["modele_automl"]
        if comparaison["automl_retenu"]
        else comparaison["modele_reference"]
    ),
    "modele_explique_shap": bundle["nom"],
    "comparaison": comparaison
}

with open(
    "reports/audit_model.json",
    "w",
    encoding="utf-8"
) as fichier:
    json.dump(
        audit,
        fichier,
        indent=4,
        ensure_ascii=False
    )

# Enregistrement MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Parc_Mobile_Explicabilite")

with mlflow.start_run(run_name="Explicabilite_SHAP"):

    mlflow.log_param("modele_explique", bundle["nom"])
    mlflow.log_param("methode", "SHAP")

    mlflow.log_artifact(
        "reports/importance_variables.csv"
    )

    mlflow.log_artifact(
        "reports/audit_model.json"
    )

    for nom in [
        "09_shap_importance.png",
        "10_shap_beeswarm.png",
        "11_shap_waterfall.png"
    ]:
        mlflow.log_artifact(str(FIGURES / nom))

print("\nExplicabilité terminée avec succès.")