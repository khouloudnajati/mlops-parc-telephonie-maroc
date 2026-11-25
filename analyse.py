from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Configuration
sns.set_theme(style="whitegrid")

SOURCE = Path("data/processed/parc_mobile.csv")
RESULTATS = Path("reports/figures")

RESULTATS.mkdir(parents=True, exist_ok=True)

# 2. Chargement des données
df = pd.read_csv(SOURCE)

# 3. Préparation des dates
df["trimestre"] = df["Période (à fin)"].str.extract(
    r"T([1-4])"
).astype(int)

df["annee"] = df["Période (à fin)"].str.extract(
    r"(\d{4})"
).astype(int)

df["date"] = pd.to_datetime({
    "year": df["annee"],
    "month": df["trimestre"] * 3,
    "day": 1
}) + pd.offsets.MonthEnd(0)

df = df.sort_values("date").reset_index(drop=True)

# 4. Informations générales
print("Dimensions :", df.shape)

print("\nPériode couverte :")
print(df["date"].min(), "à", df["date"].max())

print("\nValeurs manquantes :")
print(df.isna().sum())

print("\nStatistiques descriptives :")
print(df.describe().round(2))

# 5. Evolution du parc mobile total
plt.figure(figsize=(12, 6))

plt.plot(
    df["date"],
    df["parc_total"] / 1000,
    color="royalblue",
    marker="o",
    markersize=3
)

plt.title("Évolution du parc de la téléphonie mobile au Maroc")
plt.xlabel("Année")
plt.ylabel("Nombre d'abonnements (millions)")
plt.tight_layout()

plt.savefig(
    RESULTATS / "01_evolution_parc_total.png",
    dpi=300
)

plt.show()

# 6. Evolution par opérateur
plt.figure(figsize=(12, 6))

operateurs = {
    "parc_maroc_telecom": "Maroc Telecom",
    "parc_orange": "Orange",
    "parc_inwi": "Inwi"
}

for colonne, nom in operateurs.items():

    plt.plot(
        df["date"],
        df[colonne] / 1000,
        label=nom
    )

plt.title("Évolution du parc mobile par opérateur")
plt.xlabel("Année")
plt.ylabel("Nombre d'abonnements (millions)")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTATS / "02_evolution_operateurs.png",
    dpi=300
)

plt.show()

# 7. Comparaison prépayé et postpayé
plt.figure(figsize=(12, 6))

plt.plot(
    df["date"],
    df["prepaye_total"] / 1000,
    label="Prépayé",
    color="green"
)

plt.plot(
    df["date"],
    df["postpaye_total"] / 1000,
    label="Postpayé",
    color="orange"
)

plt.title("Évolution des abonnements prépayés et postpayés")
plt.xlabel("Année")
plt.ylabel("Nombre d'abonnements (millions)")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTATS / "03_prepaye_postpaye.png",
    dpi=300
)

plt.show()

# 8. Taux de croissance trimestriel
df["croissance_trimestrielle"] = (
    df["parc_total"].pct_change() * 100
)

plt.figure(figsize=(12, 6))

plt.bar(
    df["date"],
    df["croissance_trimestrielle"],
    width=60,
    color="teal"
)

plt.axhline(0, color="black")

plt.title("Taux de croissance trimestriel du parc mobile")
plt.xlabel("Année")
plt.ylabel("Croissance (%)")
plt.tight_layout()

plt.savefig(
    RESULTATS / "04_croissance_trimestrielle.png",
    dpi=300
)

plt.show()

# 9. Parts de marché du dernier trimestre
derniere_observation = df.iloc[-1]

valeurs = [
    derniere_observation["parc_maroc_telecom"],
    derniere_observation["parc_orange"],
    derniere_observation["parc_inwi"]
]

plt.figure(figsize=(8, 8))

plt.pie(
    valeurs,
    labels=["Maroc Telecom", "Orange", "Inwi"],
    autopct="%1.1f%%",
    colors=["royalblue", "orange", "purple"],
    startangle=90
)

plt.title(
    "Parts de marché - "
    + derniere_observation["Période (à fin)"]
)

plt.tight_layout()

plt.savefig(
    RESULTATS / "05_parts_marche.png",
    dpi=300
)

plt.show()

# 10. Matrice de corrélation
colonnes = [
    "parc_maroc_telecom",
    "parc_orange",
    "parc_inwi",
    "prepaye_total",
    "postpaye_total",
    "parc_total"
]

plt.figure(figsize=(10, 8))

sns.heatmap(
    df[colonnes].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.title("Matrice de corrélation")
plt.tight_layout()

plt.savefig(
    RESULTATS / "06_correlation.png",
    dpi=300
)

plt.show()

print("\nAnalyse exploratoire terminée.")
print("Graphiques sauvegardés dans :", RESULTATS)