import pandas as pd

# Cargar el CSV
df = pd.read_csv("data/grocery.csv")

# Mostrar columnas y primeras filas
print("Columnas disponibles:")
print(df.columns)

print("\nPrimeras filas del dataset:")
print(df.head(5))
