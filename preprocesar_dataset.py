# preprocesar_dataset.py
import pandas as pd

# Cargar CSV original
df = pd.read_csv("data/grocery.csv")

# Renombrar columna mal escrita <--- error ded descarga desde kaggle
df = df.rename(columns={"Catagory": "Category"})

# Llenar vacíos con string vacío
df["Product_Name"] = df["Product_Name"].fillna("")
df["Category"] = df["Category"].fillna("")

# Crear nueva columna: texto base para embeddings
df["texto_producto"] = df["Product_Name"] + " - " + df["Category"]

# Guardar dataset preprocesado
df.to_csv("data/productos_procesados.csv", index=False)

print("Dataset procesado y guardado en data/productos_procesados.csv")
print(df[["Product_Name", "Category", "texto_producto"]].head())
