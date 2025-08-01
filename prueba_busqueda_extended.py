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
    elif "for gym" in query or "gym food" in query:
        return "high protein food"
    elif "not eat" in query or "i can't eat" in query:
        return "foods to avoid"
    elif "sweet" in query:
        return "desserts or candies"
    elif "eat with coffee" in query or "with coffee" in query:
        return "snacks, biscuits or pastries that go well with coffee"
    elif "for breakfast" in query:
        return "breakfast foods like eggs, toast, or cereal"
    elif "quick meal" in query or "fast to prepare" in query:
        return "ready-to-eat or instant meals"
    elif "healthy" in query:
        return "nutritious food with low fat and sugar"
    elif "cheap food" in query or "low cost" in query:
        return "affordable grocery items"
    elif "snack at night" in query or "night snack" in query:
        return "light foods or snacks to eat at night"
    elif "vegan" in query:
        return "plant-based food with no animal products"
    elif "cold drink" in query:
        return "beverages served cold, like juice or soda"
    elif "hot drink" in query:
        return "hot beverages like coffee or tea"
    elif "kids" in query:
        return "snacks or foods suitable for children"
    elif "party food" in query or "food for party" in query:
        return "appetizers or finger foods for social events"
    elif "food for travel" in query:
        return "portable or non-perishable food items"
    elif "office food" in query or "work lunch" in query:
        return "lunch meals or snacks for office"
    elif "hangover" in query:
        return "foods or drinks to ease hangover"
    return query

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
