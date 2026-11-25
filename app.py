import os

import streamlit as st
import pandas as pd
import requests
import plotly.express as px

# Configuration
st.set_page_config(
    page_title="Telecom Maroc",
    page_icon="📱",
    layout="wide"
)

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

# Fonctions de communication avec FastAPI
def get_api(route):
    response = requests.get(
        f"{API_URL}/{route}",
        timeout=10
    )
    response.raise_for_status()
    return response.json()


# Chargement des données
try:
    historique = pd.DataFrame(get_api("historique"))
    metrics = get_api("metrics")
    prevision = get_api("prevision")
    health = get_api("health")

except requests.RequestException:
    st.error("Impossible de se connecter à FastAPI.")
    st.stop()


# Préparation des dates
historique["annee"] = historique["Période (à fin)"].str.extract(
    r"(\d{4})"
).astype(int)

historique["trimestre"] = historique["Période (à fin)"].str.extract(
    r"T([1-4])"
).astype(int)

historique = historique.sort_values(
    ["annee", "trimestre"]
).reset_index(drop=True)

historique["parc_millions"] = historique["parc_total"] / 1000

historique["croissance"] = (
    historique["parc_total"].pct_change() * 100
)


# Menu latéral
with st.sidebar:

    st.title("📱 Telecom Maroc")

    st.caption("Projet MLOps — EMSI")

    st.success("API FastAPI connectée")

    page = st.radio(
        "Navigation",
        [
            "Tableau de bord",
            "Prévision",
            "Performances",
            "Données historiques",
            "À propos"
        ]
    )

    st.divider()

    st.write("**Source :** ANRT")
    st.write("**Fréquence :** Trimestrielle")
    st.write("**Modèle :**", health["modele"])


# PAGE 1 : Tableau de bord
if page == "Tableau de bord":

    st.title("Parc de la téléphonie mobile au Maroc")

    st.caption(
        "Analyse et prévision des abonnements mobiles "
        "à partir des données ouvertes de l'ANRT"
    )

    c1, c2, c3, c4 = st.columns(4)

    derniere_valeur = historique["parc_millions"].iloc[-1]

    c1.metric(
        "Parc mobile actuel",
        f"{derniere_valeur:.3f} M"
    )

    c2.metric(
        "Croissance trimestrielle",
        f"{historique['croissance'].iloc[-1]:.2f} %"
    )

    c3.metric(
        "Nombre d'observations",
        len(historique)
    )

    c4.metric(
        "Prévision",
        f"{prevision['parc_millions']:.3f} M"
    )

    st.subheader("Évolution historique")

    annees = st.slider(
        "Période d'analyse",
        min_value=int(historique["annee"].min()),
        max_value=int(historique["annee"].max()),
        value=(
            int(historique["annee"].min()),
            int(historique["annee"].max())
        )
    )

    donnees = historique[
        historique["annee"].between(*annees)
    ]

    fig = px.line(
        donnees,
        x="Période (à fin)",
        y="parc_millions",
        markers=True,
        labels={
            "Période (à fin)": "Trimestre",
            "parc_millions": "Abonnements (millions)"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Croissance trimestrielle")

    fig2 = px.bar(
        donnees,
        x="Période (à fin)",
        y="croissance",
        labels={"croissance": "Croissance (%)"}
    )

    st.plotly_chart(fig2, use_container_width=True)


# PAGE 2 : Prévision
elif page == "Prévision":

    st.title("Prévision du parc mobile")

    st.subheader("Prévision automatique")

    c1, c2, c3 = st.columns(3)

    c1.metric("Période", prevision["periode"])

    c2.metric(
        "Abonnements prévus",
        f"{prevision['parc_millions']:.3f} M"
    )

    c3.metric("Modèle", prevision["modele"])

    st.divider()

    st.subheader("Simulation personnalisée")

    st.info(
        "Les valeurs historiques doivent être saisies "
        "en milliers d'abonnements."
    )

    derniere_annee = int(historique["annee"].iloc[-1])
    dernier_trimestre = int(historique["trimestre"].iloc[-1])

    prochaine_annee = (
        derniere_annee + 1
        if dernier_trimestre == 4
        else derniere_annee
    )

    prochain_trimestre = (
        1 if dernier_trimestre == 4
        else dernier_trimestre + 1
    )

    with st.form("prediction"):

        c1, c2 = st.columns(2)

        annee = c1.number_input(
            "Année",
            min_value=2006,
            max_value=2100,
            value=prochaine_annee
        )

        trimestre = c2.selectbox(
            "Trimestre",
            [1, 2, 3, 4],
            index=prochain_trimestre - 1
        )

        lag_1 = st.number_input(
            "Trimestre précédent (lag_1)",
            min_value=1.0,
            value=float(historique["parc_total"].iloc[-1])
        )

        lag_2 = st.number_input(
            "Deux trimestres avant (lag_2)",
            min_value=1.0,
            value=float(historique["parc_total"].iloc[-2])
        )

        lag_3 = st.number_input(
            "Trois trimestres avant (lag_3)",
            min_value=1.0,
            value=float(historique["parc_total"].iloc[-3])
        )

        lag_4 = st.number_input(
            "Quatre trimestres avant (lag_4)",
            min_value=1.0,
            value=float(historique["parc_total"].iloc[-4])
        )

        bouton = st.form_submit_button(
            "Calculer la prévision",
            type="primary"
        )

    if bouton:

        payload = {
            "annee": int(annee),
            "trimestre": int(trimestre),
            "lag_1": lag_1,
            "lag_2": lag_2,
            "lag_3": lag_3,
            "lag_4": lag_4
        }

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=10
            )

            response.raise_for_status()

            resultat = response.json()

            st.success("Prévision calculée avec succès")

            st.metric(
                f"Prévision {resultat['periode']}",
                f"{resultat['parc_millions']:.3f} millions"
            )

            st.write("Modèle utilisé :", resultat["modele"])

        except requests.RequestException as erreur:
            st.error(f"Erreur API : {erreur}")


# PAGE 3 : Performances
elif page == "Performances":

    st.title("Performances du modèle")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE CV", f"{metrics['MAE_CV']:.2f}")
    c2.metric("MAE test", f"{metrics['MAE']:.2f}")
    c3.metric("RMSE", f"{metrics['RMSE']:.2f}")
    c4.metric("MAPE", f"{metrics['MAPE']:.2f} %")

    st.subheader("Modèle sélectionné")

    st.write(metrics["Modele"])

    if metrics["MAPE"] < 5:
        st.success("Seuil de qualité respecté : MAPE < 5 %")
    else:
        st.warning("Seuil de qualité non atteint")

    st.markdown("""
    ### Métriques d'évaluation

    - **MAE** : erreur absolue moyenne.
    - **RMSE** : erreur quadratique moyenne racine.
    - **MAPE** : erreur moyenne en pourcentage.
    - **MAE CV** : erreur moyenne en validation chronologique.

    La MAE et la RMSE sont exprimées en milliers
    d'abonnements.
    """)


# PAGE 4 : Données historiques
elif page == "Données historiques":

    st.title("Données historiques ANRT")

    st.dataframe(
        historique,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Télécharger les données CSV",
        data=historique.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="historique_parc_mobile.csv",
        mime="text/csv"
    )


# PAGE 5 : À propos
else:

    st.title("À propos du projet")

    st.markdown("""
    ### Analyse et prévision du parc mobile au Maroc

    **Établissement :** EMSI Rabat

    **Filière :** Intelligence Artificielle et Data

    **Module :** Déploiement d'applications intelligentes

    **Enseignante :** Pr. Hafssa NACIRI

    **Année universitaire :** 2026-2027

    ### Technologies utilisées

    - Python et Scikit-learn
    - MLflow
    - Git et DVC
    - AutoML
    - SHAP
    - FastAPI
    - Streamlit

    ### Source des données

    Agence Nationale de Réglementation des
    Télécommunications (ANRT).

    Portail Open Data Maroc : https://data.gov.ma/
    """)