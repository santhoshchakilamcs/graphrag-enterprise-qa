"""GraphRAG Enterprise QA — live demo web app (FastAPI).

Serves the project landing page AND the real rule-based GraphRAG
system from one site, so anyone can test it in a browser: type a
business question, get the answer computed by traversing the knowledge
graph, with the evidence lines that show how it was derived.

Rule-based mode only: no model downloads, no LLM mode, no embedding
mode. The graph is built once at startup from the repo's data/ CSVs.

Run from the repo root:
    python3 -m venv app/.venv
    source app/.venv/bin/activate
    pip install -r app/requirements.txt
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000 in a browser.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from graphrag_enterprise_qa.graph_build import build_graph, graph_stats  # noqa: E402
from graphrag_enterprise_qa.qa import answer_question  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
QUESTIONS_PATH = REPO_ROOT / "src" / "graphrag_enterprise_qa" / "questions.json"

GRAPH = None
IDX = None
QUESTIONS: list[dict] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global GRAPH, IDX, QUESTIONS
    GRAPH, IDX = build_graph(str(REPO_ROOT / "data"))
    QUESTIONS = json.loads(QUESTIONS_PATH.read_text())
    yield


app = FastAPI(title="GraphRAG Enterprise QA", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class AskResponse(BaseModel):
    answer: str
    evidence: list[str]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    stats = graph_stats(GRAPH)
    return {
        "status": "ok",
        "mode": "rule-based",
        "nodes": stats["total_nodes"],
        "edges": stats["total_edges"],
        "questions": len(QUESTIONS),
    }


@app.get("/questions")
def questions():
    return [{"id": q["id"], "question": q["question"]} for q in QUESTIONS]


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty")
    answer, evidence = answer_question(question, GRAPH, IDX)
    return AskResponse(answer=answer, evidence=evidence)
