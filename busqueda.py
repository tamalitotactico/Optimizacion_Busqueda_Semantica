import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# --- Cargar modelo y datos (solo una vez) ---
df = pd.read_csv("data/productos_procesados.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("embeddings/faiss_index.bin")

# --- Reformulación semántica contextual ---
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
    return query

# --- Filtro personalizado por contexto ---
def filtrar_resultados(nombre_producto, consulta_original):
    nombre = nombre_producto.lower()
    consulta = consulta_original.lower()
    if "with cookies" in consulta and "cookie" in nombre:
        return False
    if "not eat" in consulta and any(p in nombre for p in ["garlic", "anchovy", "tuna"]):
        return False
    return True

# --- Función principal que usa la interfaz web ---
def buscar_producto(consulta_original: str):
    consulta_reformulada = rewrite_query(consulta_original)
    vector = model.encode([consulta_reformulada], normalize_embeddings=True)
    D, I = index.search(np.array(vector), k=30)

    resultados = []
    vistos = set()
    mostrados = 0

    for idx, score in zip(I[0], D[0]):
        if idx >= len(df):
            continue
        item = df.iloc[idx]
        nombre = item['Product_Name']
        if nombre in vistos or not filtrar_resultados(nombre, consulta_original):
            continue
        vistos.add(nombre)
        texto = f"{nombre} ({item['Category']}) - ${item['Unit_Price']} - Stock: {item['Stock_Quantity']}"
        resultados.append((texto, score))
        mostrados += 1
        if mostrados >= 10:
            break

    return resultados
