"""RAG de Banco Faro.

    python src/rag.py "pregunta"      responde con los documentos y cita las fuentes
    python src/rag.py --reconstruir   vuelve a construir la colección en Qdrant
"""

import argparse
import atexit
import os
import re
import time
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

RAIZ = Path(__file__).resolve().parent.parent
DOCS = RAIZ / "data" / "raw" / "docs"
load_dotenv(RAIZ / ".env")

# Decisión de Pau: título de los chunks del aviso, que no tiene títulos propios.
AVISO = "aviso-fiestas.md"
AVISO_TITULO = "Aviso de fiestas de Navidad 2026"
AVISO_SECCION = "Cambios del 22 de diciembre al 6 de enero"
# PROVISIONAL: tamaño de los chunks del aviso (cada párrafo trata un tema).
AVISO_CHUNK = 300

# Idioma por palabras frecuentes: gana el idioma con más apariciones.
PALABRAS = {
    "es": {"el", "la", "de", "que", "y", "en", "los", "las", "un", "una", "por", "con", "para", "es", "se"},
    "en": {"the", "and", "of", "to", "you", "in", "is", "for", "with", "your", "are", "a", "can", "or", "we"},
}


def detectar_idioma(texto):
    tokens = re.findall(r"[a-záéíóúñü]+", texto.lower())
    cuentas = {idioma: sum(t in palabras for t in tokens) for idioma, palabras in PALABRAS.items()}
    return max(cuentas, key=cuentas.get)


def partir(carpeta=DOCS):
    """Devuelve una lista de chunks {texto, fuente, seccion, idioma}."""
    por_titulos = MarkdownHeaderTextSplitter([("#", "titulo"), ("##", "seccion")])
    por_tamano = RecursiveCharacterTextSplitter(chunk_size=AVISO_CHUNK, chunk_overlap=0)
    chunks = []
    for archivo in sorted(carpeta.glob("*.md")):
        texto = archivo.read_text(encoding="utf-8")
        idioma = detectar_idioma(texto)
        if archivo.name == AVISO:
            partes = [(AVISO_TITULO, AVISO_SECCION, t) for t in por_tamano.split_text(texto)]
        else:
            partes = [(d.metadata.get("titulo", ""), d.metadata.get("seccion", ""), d.page_content)
                      for d in por_titulos.split_text(texto)]
        for titulo, seccion, contenido in partes:
            chunks.append({
                "texto": f"{titulo}\n{seccion}\n\n{contenido.strip()}",
                "fuente": archivo.name,
                "seccion": seccion,
                "idioma": idioma,
            })
    return chunks


def embeber(textos, lote=64):
    """Embebe una lista de textos con el modelo de embeddings del gateway."""
    url = f"{os.environ['LLM_API_URL']}/v1/embeddings"
    cabeceras = {"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"}
    vectores = []
    for i in range(0, len(textos), lote):
        cuerpo = {"model": os.environ["EMBEDDING_MODEL"], "input": textos[i:i + lote]}
        for intento in range(5):
            r = requests.post(url, headers=cabeceras, json=cuerpo, timeout=60)
            if r.status_code != 429:
                break
            time.sleep(2 ** intento * 5)  # límite del gateway: 40 peticiones por minuto
        r.raise_for_status()
        datos = sorted(r.json()["data"], key=lambda d: d["index"])
        vectores += [d["embedding"] for d in datos]
    return vectores


# --- Sección 3: la colección en Qdrant -------------------------------------

from qdrant_client import QdrantClient, models

QDRANT_DIR = RAIZ / "models" / "qdrant"
COLECCION = "banco_faro"
# PROVISIONAL (decisión de Pau, sección 4): con 0,47 ninguna pregunta con respuesta
# se queda fuera; las dos sin respuesta (0,533 y 0,570) pasan y las frena el prompt.
UMBRAL = 0.47
_cliente = None


def cliente():
    """Un solo cliente por proceso: Qdrant local bloquea la carpeta mientras está abierta."""
    global _cliente
    if _cliente is None:
        _cliente = QdrantClient(path=str(QDRANT_DIR))
        atexit.register(_cliente.close)  # cierra antes de que Python se apague
    return _cliente


def construir_coleccion(chunks=None, vectores=None):
    """(Re)crea la colección: un punto por chunk, distancia coseno, datos del chunk en el payload."""
    chunks = chunks or partir()
    vectores = vectores or embeber([c["texto"] for c in chunks])
    qc = cliente()
    if qc.collection_exists(COLECCION):
        qc.delete_collection(COLECCION)
    qc.create_collection(
        COLECCION,
        vectors_config=models.VectorParams(size=len(vectores[0]), distance=models.Distance.COSINE),
    )
    qc.upsert(COLECCION, points=[
        models.PointStruct(id=i, vector=v, payload=c) for i, (c, v) in enumerate(zip(chunks, vectores))
    ])
    return qc.count(COLECCION).count


def buscar(pregunta, k=3, idioma=None, min_score=UMBRAL):
    """Devuelve los k fragmentos más parecidos: [{puntaje, fuente, seccion, texto}, ...]."""
    qc = cliente()
    if not qc.collection_exists(COLECCION):
        construir_coleccion()
    filtro = None
    if idioma:
        filtro = models.Filter(must=[models.FieldCondition(key="idioma", match=models.MatchValue(value=idioma))])
    respuesta = qc.query_points(
        COLECCION, query=embeber([pregunta])[0], query_filter=filtro,
        limit=k, score_threshold=min_score, with_payload=True,
    )
    return [{"puntaje": round(p.score, 3), "fuente": p.payload["fuente"],
             "seccion": p.payload["seccion"], "texto": p.payload["texto"]} for p in respuesta.points]


# --- Sección 5: responder desde la terminal --------------------------------

# PROVISIONAL: system prompt del RAG (lo revisa Pau).
PROMPT_RAG = """Eres el asistente de Banco Faro. Hoy es {hoy}.
Responde solo con la información de los fragmentos que te paso, en el idioma de la pregunta.
Después de cada dato, cita entre corchetes el documento y la sección: [documento → sección].
Si los fragmentos no responden la pregunta, di que no lo sabes. No inventes datos.
Si dos fragmentos dicen cosas distintas, dilo y cita los dos.
Ten en cuenta las fechas: un dato antiguo o que solo vale unos días no es el vigente."""

NO_LO_SE = "No lo sé: no encuentro esa información en los documentos de Banco Faro."


def chat(mensajes, tools=None):
    """Llama al modelo de chat del gateway (formato OpenAI) y devuelve la respuesta en JSON."""
    url = f"{os.environ['LLM_API_URL']}/v1/chat/completions"
    cabeceras = {"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"}
    cuerpo = {"model": os.environ["LLM_MODEL"], "messages": mensajes}
    if tools:
        cuerpo["tools"] = tools
    for intento in range(5):
        r = requests.post(url, headers=cabeceras, json=cuerpo, timeout=120)
        if r.status_code != 429:
            break
        time.sleep(2 ** intento * 5)
    r.raise_for_status()
    return r.json()


def responder(pregunta):
    """Busca, y si algún fragmento pasa el umbral, pide al modelo una respuesta con citas."""
    fragmentos = buscar(pregunta)
    if not fragmentos:
        return {"respuesta": NO_LO_SE, "fragmentos": [], "llamo_al_modelo": False}
    contexto = "\n\n".join(f"[{f['fuente']} → {f['seccion']}]\n{f['texto']}" for f in fragmentos)
    mensajes = [
        {"role": "system", "content": PROMPT_RAG.format(hoy=date.today().isoformat())},
        {"role": "user", "content": f"Fragmentos:\n\n{contexto}\n\nPregunta: {pregunta}"},
    ]
    respuesta = chat(mensajes)["choices"][0]["message"]["content"]
    return {"respuesta": respuesta, "fragmentos": fragmentos, "llamo_al_modelo": True}


def main():
    parser = argparse.ArgumentParser(description="RAG de Banco Faro")
    parser.add_argument("pregunta", nargs="?", help="la pregunta del cliente")
    parser.add_argument("--reconstruir", action="store_true", help="vuelve a construir la colección")
    args = parser.parse_args()
    if args.reconstruir:
        print(f"Colección reconstruida: {construir_coleccion()} chunks en {QDRANT_DIR.relative_to(RAIZ)}")
    if args.pregunta:
        r = responder(args.pregunta)
        print(r["respuesta"])
        print("\n--- Fragmentos usados" + ("" if r["llamo_al_modelo"] else " (ninguno pasa el umbral; no se llamó al modelo)"))
        for f in r["fragmentos"]:
            print(f"{f['puntaje']:.3f}  {f['fuente']} → {f['seccion']}")
    elif not args.reconstruir:
        parser.print_help()


if __name__ == "__main__":
    main()
