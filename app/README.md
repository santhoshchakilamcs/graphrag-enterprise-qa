# Website (FastAPI)

A multi-page website for the real rule-based GraphRAG system. The graph
is built once at startup from the repo's `data/` CSVs (about 30 ms), and
every answer is computed live by traversing it. No model downloads.

## Pages

| Path | What it does |
|---|---|
| `/` | Landing page: the problem, how it works, the graph schema, headline results, honest limits |
| `/ask` | Ask a business question. Shows the answer, the parsed intent and entities, the evidence, latency, and **the subgraph the answer was computed from** (seed node, the relations walked, the answer highlighted). Questions are shareable: `/ask?q=...` |
| `/explore` | Search any customer, product, supplier, employee, category or shipper, see its attributes and neighbors, and click through the graph. Linkable: `/explore?id=Customer:ALFKI` |
| `/benchmark` | All 20 eval questions: ground truth vs GraphRAG, LLM mode, TF-IDF and embedding RAG, from `results.json` |
| `/docs` | Interactive API docs (OpenAPI) |

## JSON API

- `GET /api/health`: graph size, mode, and graph build time
- `GET /api/questions`: the 20 eval questions
- `POST /api/ask` `{"question": "..."}`: returns `answer`, `known`, `evidence`, `intent`, `entities`, `years`, `countries`, `subgraph` (`nodes`, `edges`, `hidden`) and `latency_ms`. A question outside the covered intents returns `"I don't know"` with `known: false`, never a made-up answer.
- `GET /api/search?q=chai`: entity name search (prefix matches first)
- `GET /api/entity/{type}:{id}`: one entity with its attributes and one-hop neighborhood
- `GET /api/schema`: node and edge counts by type
- `GET /api/results`: the stored evaluation results

The original endpoints are unchanged: `GET /health`, `GET /questions`, `POST /ask` (`{"answer", "evidence"}`).

## Run locally

From the repo root:

```bash
python3 -m venv app/.venv
source app/.venv/bin/activate
pip install -r app/requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000.

## Run with Docker

```bash
docker build -t graphrag-qa .
docker run -p 8000:8000 graphrag-qa
```

The container listens on `$PORT` (default 8000), so it runs as-is on Render, Railway, Fly.io or Cloud Run.

## Tests

```bash
python -m pytest tests/test_app.py -q
```

## Files

- `app/main.py`: routes, page rendering, the JSON API
- `app/graph_view.py`: turns a traversal into a drawable subgraph (capped at 14 nodes per hop, with hidden counts reported); entity search and neighborhoods. It only reads the graph and never changes an answer.
- `app/templates/`: Jinja2 pages (`base.html` layout, `home`, `ask`, `explore`, `benchmark`)
- `app/static/`: `style.css`, `graph.js` (layered SVG graph renderer), `ask.js`, `explore.js`
