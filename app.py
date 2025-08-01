import gradio as gr
from busqueda import buscar_producto

def interfaz_busqueda(query):
    resultados = buscar_producto(query)
    if not resultados:
        return "No se encontraron resultados."
    
    salida = ""
    for producto, score in resultados:
        salida += f"🔹 {producto} (Relevancia: {score:.2f})\n"
    return salida

app = gr.Interface(
    fn=interfaz_busqueda,
    inputs=gr.Textbox(lines=2, placeholder="Escribe tu búsqueda aquí...", label="Buscar producto"),
    outputs=gr.Textbox(label="Resultados"),
    title="Buscador Semántico de Inventario",
    description="Introduce una consulta para encontrar productos relacionados semánticamente.",
)

if __name__ == "__main__":
    app.launch()
