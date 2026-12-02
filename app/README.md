# Live demo web app

Serves the project landing page and the real rule-based GraphRAG system
from one site, so anyone can test it in a browser: type a business
question, get the answer computed by traversing the knowledge graph,
with the evidence lines that show how it was derived.

Rule-based mode only: no model downloads, no LLM mode, no embedding
mode. The graph is built once at startup from the repo's `data/` CSVs.

## Run locally

From the repo root:

```bash
python3 -m venv app/.venv
source app/.venv/bin/activate
pip install -r app/requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000 in a browser.

## Endpoints

- `GET /` — the landing page with the Try it demo
- `GET /health` — `{"status": "ok", "mode": "rule-based", "nodes": 1047, "edges": 4799, "questions": 20}`
- `GET /questions` — the 20 eval questions (`id` + `question`)
- `POST /ask` — `{"question": "..."}` returns `{"answer": "...", "evidence": [...]}`. A question outside the covered intents returns `"I don't know"` with empty evidence, never a made-up answer.

## Files

- `app/main.py` — the FastAPI app
- `app/static/index.html` — the landing page plus the Try it demo section
- `app/requirements.txt` — app-only dependencies (fastapi, uvicorn, networkx, pandas)
