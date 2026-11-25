from pathlib import Path
import pandas as pd

# 1. Chemins des fichiers
SOURCE = Path("data/raw/parc_telephonie_mobile.xlsx")
DESTINATION = Path("data/processed/parc_mobile.csv")

# 2. Chargement des données brutes
df = pd.read_excel(SOURCE, header=None)

print("Dimensions initiales :", df.shape)

# 3. Suppression des lignes et colonnes entièrement vides
df = df.dropna(how="all")
df = df.dropna(axis=1, how="all")

# 4. Recherche de l'en-tête du tableau
ligne_entete = None

for index, row in df.iterrows():
    valeurs = {
        str(valeur).strip().upper()
        for valeur in row.dropna()
    }

    if {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"}.issubset(valeurs):
        ligne_entete = index
        break

if ligne_entete is None:
    raise ValueError("Impossible de détecter automatiquement les en-têtes.")

print("Ligne des en-têtes :", ligne_entete)

# 5. Lecture du véritable tableau
df = pd.read_excel(SOURCE, header=ligne_entete)

df.columns = df.columns.astype(str).str.strip()

df = df.dropna(how="all")
df = df.dropna(axis=1, how="all")

print("\nColonnes détectées :")
print(df.columns.tolist())

# 6. Renommage des indicateurs
colonnes = {
    "A": "postpaye_maroc_telecom",
    "B": "postpaye_orange",
    "C": "postpaye_inwi",
    "D": "postpaye_total",
    "E": "prepaye_maroc_telecom",
    "F": "prepaye_orange",
    "G": "prepaye_inwi",
    "H": "prepaye_total",
    "I": "parc_maroc_telecom",
    "J": "parc_orange",
    "K": "parc_inwi",
    "L": "parc_total"
}

df = df.rename(columns=colonnes)

# 7. Conversion des indicateurs en valeurs numériques
indicateurs = [
    colonne for colonne in colonnes.values()
    if colonne in df.columns
]

for colonne in indicateurs:
    df[colonne] = pd.to_numeric(
        df[colonne].astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False),
        errors="coerce"
    )

# 8. Vérification de la variable cible
if "parc_total" not in df.columns:
    raise ValueError("La colonne parc_total est absente.")

# 9. Suppression des observations sans variable cible
df = df.dropna(subset=["parc_total"])

# 10. Suppression des doublons
df = df.drop_duplicates()

# 11. Réinitialisation des index
df = df.reset_index(drop=True)

# 12. Vérification des valeurs manquantes
print("\nValeurs manquantes par colonne :")
print(df.isna().sum())

# 13. Statistiques descriptives
print("\nStatistiques descriptives :")
print(df[indicateurs].describe().round(2))

# 14. Création du dossier de destination
DESTINATION.parent.mkdir(parents=True, exist_ok=True)

# 15. Sauvegarde des données nettoyées
df.to_csv(DESTINATION, index=False, encoding="utf-8-sig")

# 16. Résultats
print("\nDimensions finales :", df.shape)

print("\nPremières observations :")
print(df.head().to_string())

print("\nDernières observations :")
print(df.tail().to_string())

print("\nFichier généré :", DESTINATION)
print("Préparation des données terminée.")