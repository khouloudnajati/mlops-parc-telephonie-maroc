import joblib
import json
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

# Configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Parc_Mobile_Registry")

# Chargement du candidat AutoML
bundle = joblib.load("models/automl_model.joblib")
modele = bundle["modele"]

with open(
    "reports/automl_metrics.json",
    encoding="utf-8"
) as fichier:
    metrics = json.load(fichier)

# Enregistrement dans le registre
with mlflow.start_run(run_name="Ridge_Candidat"):

    mlflow.log_param("modele", bundle["nom"])

    mlflow.log_metrics({
        "MAE_CV": metrics["MAE_CV"],
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "MAPE": metrics["MAPE"]
    })

    model_info = mlflow.sklearn.log_model(
        sk_model=modele,
        name="model",
        registered_model_name="parc-mobile-ridge"
    )

    client = MlflowClient()

    version = model_info.registered_model_version

    client.set_registered_model_alias(
        name="parc-mobile-ridge",
        alias="candidate",
        version=version
    )

    client.set_model_version_tag(
        name="parc-mobile-ridge",
        version=version,
        key="statut",
        value="candidat"
    )

    print("Modele enregistre avec succes")
    print("Nom : parc-mobile-ridge")
    print("Version :", version)
    print("Alias : candidate")