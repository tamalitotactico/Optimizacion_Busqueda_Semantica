# preprocesar_dataset.py
import pandas as pd
import re

# Cargar CSV original
df = pd.read_csv("data/grocery.csv")

# Renombrar columna mal escrita (por error de origen)
df = df.rename(columns={"Catagory": "Category"})

# Llenar vacíos con string vacío
df["Product_Name"] = df["Product_Name"].fillna("")
df["Category"] = df["Category"].fillna("")

# Crear texto base unificado
df["texto_producto"] = df["Product_Name"] + " - " + df["Category"]

# Normalizar: minúsculas y eliminación de caracteres no alfanuméricos (excepto guión y espacio)
def normalizar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r"[^a-z0-9\s\-]", "", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

df["texto_producto"] = df["texto_producto"].apply(normalizar_texto)

# Guardar dataset preprocesado
df.to_csv("data/productos_procesados.csv", index=False)

print("Dataset procesado y guardado en data/productos_procesados.csv")
print(df[["Product_Name", "Category", "texto_producto"]].head())
