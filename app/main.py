"""GraphRAG Enterprise QA — the website (FastAPI + Jinja2).

Pages:
    /            landing page: the problem, how it works, headline results
    /ask         ask a business question; see the answer, the evidence,
                 and the part of the knowledge graph it was computed from
    /explore     search any customer, product, supplier, employee,
                 category or shipper and browse its neighbors
    /benchmark   all 20 eval questions, ground truth vs every system
    /docs        interactive API docs (FastAPI's OpenAPI UI)

JSON API (under /api):
    GET  /api/health              graph size and mode
    GET  /api/questions           the 20 eval questions
    POST /api/ask                 answer + evidence + intent + subgraph
    GET  /api/search?q=...        entity name search
    GET  /api/entity/{node_id}    one entity, its attributes and neighbors
    GET  /api/schema              node and edge counts by type
    GET  /api/results             the stored evaluation results

The original endpoints (/health, /questions, POST /ask) are kept for
backward compatibility.

Rule-based mode only: no model downloads. The graph is built once at
startup from the repo's data/ CSVs.

Run from the repo root:
    python3 -m venv app/.venv
    source app/.venv/bin/activate
    pip install -r app/requirements.txt
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(APP_DIR))

from graphrag_enterprise_qa.graph_build import build_graph, graph_stats  # noqa: E402
from graphrag_enterprise_qa.qa import UNKNOWN, _dispatch, parse_question  # noqa: E402

import graph_view  # noqa: E402

QUESTIONS_PATH = REPO_ROOT / "src" / "graphrag_enterprise_qa" / "questions.json"
RESULTS_PATH = REPO_ROOT / "results.json"
GITHUB_URL = "https://github.com/santhoshchakilamcs/graphrag-enterprise-qa"

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = time.perf_counter()
    graph, idx = build_graph(str(REPO_ROOT / "data"))
    STATE["graph"] = graph
    STATE["idx"] = idx
    STATE["stats"] = graph_stats(graph)
    STATE["questions"] = json.loads(QUESTIONS_PATH.read_text())
    STATE["results"] = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else None
    STATE["build_ms"] = round((time.perf_counter() - started) * 1000)
    yield
    STATE.clear()


app = FastAPI(
    title="GraphRAG Enterprise QA",
    description="Answer business questions by traversing a knowledge graph built from Northwind ERP data.",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
templates = Jinja2Templates(directory=APP_DIR / "templates")


# --- models ------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class AskResponse(BaseModel):
    answer: str
    evidence: list[str]


class GraphNode(BaseModel):
    id: str
    label: str
    type: str
    layer: int
    seed: bool
    highlight: bool


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str


class HiddenCount(BaseModel):
    layer: int
    type: str
    shown: int
    total: int


class Subgraph(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    hidden: list[HiddenCount]


class AskDetailResponse(BaseModel):
    question: str
    answer: str
    known: bool
    evidence: list[str]
    intent: str | None
    entities: dict[str, list[str]]
    years: list[int]
    countries: list[str]
    subgraph: Subgraph | None
    latency_ms: float


# --- helpers -----------------------------------------------------------------


def _answer(question: str) -> AskDetailResponse:
    question = question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty")
    g, idx = STATE["graph"], STATE["idx"]
    started = time.perf_counter()
    parsed = parse_question(question, idx)
    answer, evidence = _dispatch(parsed, g, idx)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    subgraph = graph_view.answer_subgraph(parsed, answer, g, idx) if answer != UNKNOWN else None
    return AskDetailResponse(
        question=question,
        answer=answer,
        known=answer != UNKNOWN,
        evidence=evidence,
        intent=parsed["intent"],
        entities=parsed["entities"],
        years=parsed["years"],
        countries=parsed["countries"],
        subgraph=subgraph,
        latency_ms=latency_ms,
    )


def _health() -> dict:
    stats = STATE["stats"]
    return {
        "status": "ok",
        "mode": "rule-based",
        "nodes": stats["total_nodes"],
        "edges": stats["total_edges"],
        "questions": len(STATE["questions"]),
    }


def _page(request: Request, template: str, active: str, **context) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        template,
        {"active": active, "github_url": GITHUB_URL, "stats": STATE["stats"], **context},
    )


# --- pages -------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request):
    return _page(request, "home.html", "home", results=STATE["results"], schema=graph_view.schema_counts(STATE["graph"]))


@app.get("/ask", response_class=HTMLResponse, include_in_schema=False)
def ask_page(request: Request, q: str = ""):
    return _page(request, "ask.html", "ask", questions=STATE["questions"], initial_question=q[:500])


@app.get("/explore", response_class=HTMLResponse, include_in_schema=False)
def explore_page(request: Request, id: str = ""):
    return _page(request, "explore.html", "explore", initial_id=id[:200])


@app.get("/benchmark", response_class=HTMLResponse, include_in_schema=False)
def benchmark_page(request: Request):
    return _page(request, "benchmark.html", "benchmark", results=STATE["results"])


# --- JSON API ----------------------------------------------------------------


@app.get("/api/health", tags=["api"])
def api_health():
    return {**_health(), "graph_build_ms": STATE["build_ms"]}


@app.get("/api/questions", tags=["api"])
def api_questions():
    return [{"id": q["id"], "question": q["question"]} for q in STATE["questions"]]


@app.post("/api/ask", response_model=AskDetailResponse, tags=["api"])
def api_ask(body: AskRequest):
    """Answer a question and return the evidence and the subgraph it came from."""
    return _answer(body.question)


@app.get("/api/search", tags=["api"])
def api_search(q: str = Query(..., min_length=1, max_length=100)):
    return graph_view.search_entities(STATE["graph"], q)


@app.get("/api/entity/{node_id:path}", tags=["api"])
def api_entity(node_id: str):
    g = STATE["graph"]
    node = graph_view.parse_key(node_id, g)
    if node is None:
        raise HTTPException(status_code=404, detail=f"no entity {node_id!r}")
    return {**graph_view.node_details(g, node), "neighborhood": graph_view.neighborhood(g, node)}


@app.get("/api/schema", tags=["api"])
def api_schema():
    return graph_view.schema_counts(STATE["graph"])


@app.get("/api/results", tags=["api"])
def api_results():
    if STATE["results"] is None:
        raise HTTPException(status_code=404, detail="results.json not found; run run_eval.py")
    return STATE["results"]


# --- original endpoints, kept for backward compatibility ---------------------


@app.get("/health", tags=["legacy"])
def health():
    return _health()


@app.get("/questions", tags=["legacy"])
def questions():
    return api_questions()


@app.post("/ask", response_model=AskResponse, tags=["legacy"])
def ask(body: AskRequest):
    result = _answer(body.question)
    return AskResponse(answer=result.answer, evidence=result.evidence)
