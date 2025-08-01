# prueba_busqueda.py mejorado con medición de tiempo 
# PRE AMBIGUEDAD SEMANTICA MITIGADA

import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import time

# Cargar dataset, modelo y FAISS
df = pd.read_csv("data/productos_procesados.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("embeddings/faiss_index.bin")

print("Búsqueda semántica interactiva de productos")
print("Escribe tu consulta en lenguaje natural (o 'salir' para terminar)\n")

while True:
    consulta = input("Buscar: ").strip()
    
    if consulta.lower() in ["salir", "exit", "q"]:
        print("Saliendo del sistema.")
        break

    # Iniciar medición de tiempo
    t0 = time.perf_counter()

    vector = model.encode([consulta], normalize_embeddings=True)
    D, I = index.search(np.array(vector), k=20)

    # Fin de medición
    t1 = time.perf_counter()
    tiempo_ms = (t1 - t0) * 1000

    print(f"\nTiempo de respuesta: {tiempo_ms:.2f} ms")
    print("Resultados similares:")

    vistos = set()
    mostrados = 0

    for idx in I[0]:
        item = df.iloc[idx]
        nombre = item['Product_Name']
        if nombre in vistos:
            continue
        vistos.add(nombre)
        print(f"- {nombre} ({item['Category']}) - ${item['Unit_Price']} - Stock: {item['Stock_Quantity']}")
        mostrados += 1
        if mostrados >= 10:
            break

    print("-" * 40)