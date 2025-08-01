import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import time

# Mitigación de ambigüedad semntica
# --------------------------

def rewrite_query(query):
    query = query.lower()
    if "with cookies" in query:
        return "drinks to accompany cookies"
    elif "for gym" in query:
        return "high protein food"
    elif "not eat" in query or "i can't eat" in query:
        return "foods to avoid"
    elif "sweet" in query:
        return "desserts or candies"
    elif "eat with coffee" in query:
        return "snacks, biscuits or pastries that go well with coffee"
    return querys

def filtrar_resultados(nombre_producto, consulta_original):
    # Evita mostrar el producto que el usuario quiere evitar o que no tiene sentido
    if "with cookies" in consulta_original.lower() and "cookie" in nombre_producto.lower():
        return False
    if "not eat" in consulta_original.lower() and any(p in nombre_producto.lower() for p in ["garlic", "anchovy", "tuna"]):
        return False
    return True

# Cargar recursos
# --------------------------

df = pd.read_csv("data/productos_procesados.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("embeddings/faiss_index.bin")

print("Búsqueda semántica interactiva de productos")
print("Escribe tu consulta en lenguaje natural (o 'salir' para terminar)\n")

# Loop principal
# --------------------------

while True:
    consulta_original = input("Buscar: ").strip()

    if consulta_original.lower() in ["salir", "exit", "q"]:
        print("Saliendo del sistema.")
        break

    # Mitigacion semantica
    consulta_reformulada = rewrite_query(consulta_original)

    # Medicion de tiempo


    t0 = time.perf_counter()
    vector = model.encode([consulta_reformulada], normalize_embeddings=True)
    D, I = index.search(np.array(vector), k=30)
    t1 = time.perf_counter()
    tiempo_ms = (t1 - t0) * 1000

    print(f"\nConsulta reformulada: {consulta_reformulada}")
    print(f"Tiempo de respuesta: {tiempo_ms:.2f} ms")
    print("Resultados similares:")

    vistos = set()
    mostrados = 0

    for idx in I[0]:
        item = df.iloc[idx]
        nombre = item['Product_Name']
        if nombre in vistos:
            continue
        if not filtrar_resultados(nombre, consulta_original):
            continue
        vistos.add(nombre)
        print(f"- {nombre} ({item['Category']}) - ${item['Unit_Price']} - Stock: {item['Stock_Quantity']}")
        mostrados += 1
        if mostrados >= 10:
            break

    print("-" * 40)
