import pandas as pd

chemin = "data/raw/parc_telephonie_mobile.xlsx"

df = pd.read_excel(chemin, header=None)

print("Dimensions :", df.shape)

print("\nContenu complet du fichier :")
print(df.to_string(index=True, header=True))