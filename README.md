# El asistente de Banco Faro

Proyecto del módulo 1A del bootcamp AI Engineering de 4Geeks, hecho a partir del template [`machine-learning-python-template`](https://github.com/4GeeksAcademy/machine-learning-python-template). Un asistente para Banco Faro, un banco digital inventado: primero un RAG que responde con los documentos del banco y después un agente que además consulta los préstamos de la clienta y paga cuotas, con el bucle escrito a mano.

> En preparación: faltan `src/rag.py`, las preguntas de prueba, `src/tools_faro.py` y `src/agente.ipynb`.

## Configuración

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # y rellenar la clave y los modelos; .env no se sube
```

`.env` necesita `LLM_API_URL`, `LLM_API_KEY`, `EMBEDDING_MODEL` y `LLM_MODEL` (un modelo de chat que soporte tools), sin espacios alrededor del `=`. Los ids van sin el prefijo `litellm/` que muestra la web de 4Geeks (con él, el gateway responde 403), p. ej. `madrid-spain/openrouter/perplexity/pplx-embed-v1-0.6b`.

## Datos

- `data/raw/docs/`: los 24 documentos de Banco Faro.
- `data/raw/banco.json`: el sistema del banco simulado (clientes, cuentas y préstamos). Se carga en memoria; los pagos no cambian el archivo.
- La colección de Qdrant se guarda en `models/` y no se sube.
