# Website (FastAPI)

A multi-page website for both rule-based GraphRAG modes. No model downloads.

- **Tables mode** answers from the Northwind CSVs in `data/`. The graph is built at startup in about 30 ms.
- **Documents mode** answers from 60 Wikipedia country articles in `data_docs/`. The index (41,343 nodes, 7,225 passages, TF-IDF) is built at startup in about 2.5 s. The whole container uses about 390 MB of memory. The corpus is committed in `data_docs/`: it's the text retrieved on 2026-12-02 that the eval ran on. `python fetch_corpus.py` re-downloads it, but Wikipedia articles change, so a fresh download may not reproduce the stored results. If `data_docs/` is missing, the site still runs and the Documents page says so.

## Pages

| Path | What it does |
|---|---|
| `/` | Landing page: the problem, how it works, the graph schema, headline results, honest limits |
| `/ask` | Ask a business question. Shows the answer, the parsed intent and entities, the evidence, latency, and **the subgraph the answer was computed from** (seed node, the relations walked, the answer highlighted). Questions are shareable: `/ask?q=...` |
| `/documents` | Ask about the capital, largest city, population, language, currency or area of 60 countries. Shows the extracted answer, the three evidence passages in rank order (the cited one outlined, the answer highlighted), and the Article → Passage → Entity graph used for reranking. Linkable: `/documents?q=...` |
| `/explore` | Search any customer, product, supplier, employee, category or shipper, see its attributes and neighbors, and click through the graph. Linkable: `/explore?id=Customer:ALFKI` |
| `/benchmark` | Both evals, question by question. Tables: ground truth vs GraphRAG, LLM mode, TF-IDF and embedding RAG (`results.json`). Documents: exact answer and citation for rule-based, TF-IDF only and the three LLMs (`results_docs.json`) |
| `/docs` | Interactive API docs (OpenAPI) |

## JSON API

- `GET /api/health`: graph size, mode, and graph build time
- `GET /api/questions`: the 20 eval questions
- `POST /api/ask` `{"question": "..."}`: returns `answer`, `known`, `evidence`, `intent`, `entities`, `years`, `countries`, `subgraph` (`nodes`, `edges`, `hidden`) and `latency_ms`. A question outside the covered intents returns `"I don't know"` with `known: false`, never a made-up answer.
- `GET /api/search?q=chai`: entity name search (prefix matches first)
- `GET /api/entity/{type}:{id}`: one entity with its attributes and one-hop neighborhood
- `GET /api/schema`: node and edge counts by type
- `GET /api/results`: the stored evaluation results

Documents mode:

- `GET /api/documents/questions`: the 20 documents-mode questions
- `POST /api/documents/ask` `{"question": "..."}`: returns `answer`, `known`, `citation`, `intent`, `doc`, `evidence` (chunk id, article, text, `cited`), `subgraph` and `latency_ms`
- `GET /api/documents/chunk/{chunk_id}`: one passage. Chunk ids contain `#`, so encode it: `/api/documents/chunk/France%231`
- `GET /api/documents/results`: the stored documents-mode results

These return 503 if the corpus hasn't been downloaded.

The original endpoints are unchanged: `GET /health`, `GET /questions`, `POST /ask` (`{"answer", "evidence"}`).

## Run locally

From the repo root:

```bash
python3 -m venv app/.venv
source app/.venv/bin/activate
pip install -r app/requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000. If you re-download the corpus with `python fetch_corpus.py`, it backs off and retries when Wikipedia rate-limits it. Set `GRAPHRAG_DOCS_DIR` to read the corpus from somewhere else.

## Run with Docker

```bash
docker build -t graphrag-qa .
docker run -p 8000:8000 graphrag-qa
```

The container listens on `$PORT` (default 8000), so it runs as-is on Render, Railway, Fly.io or Cloud Run. The image includes the committed corpus (it falls back to downloading it if `data_docs/` is missing). Measured with `docker stats`, the container uses about 390 MB with both modes loaded. It answered all 40 benchmark questions under a 512 MB limit, so 512 MB free tiers work, but with only about 125 MB to spare. 1 GB is the comfortable choice.

## Tests

```bash
python -m pytest tests/test_app.py -q
```

## Files

- `app/main.py`: routes, page rendering, the JSON API
- `app/graph_view.py`: turns a traversal into a drawable subgraph (capped at 14 nodes per hop, with hidden counts reported); entity search and neighborhoods. It only reads the graph and never changes an answer.
- `app/templates/`: Jinja2 pages (`base.html` layout, `home`, `ask`, `documents`, `explore`, `benchmark`)
- `app/static/`: `style.css`, `graph.js` (layered SVG graph renderer), `ask.js`, `documents.js`, `explore.js`
