# generar_embeddings.py
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Cargar dataset procesado
df = pd.read_csv("data/productos_procesados.csv")

# Cargar modelo de embeddings
print("Cargando modelo all-MiniLM-L6-v2...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generar vectores para cada texto de producto
print("Generando embeddings...")
textos = df["texto_producto"].tolist()
embeddings = model.encode(textos, show_progress_bar=True)

# Crear índice FAISS
print("Creando índice FAISS...")
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

# Guardar índice en disco
faiss.write_index(index, "embeddings/faiss_index.bin")

print("Embeddings generados y FAISS index guardado.")
