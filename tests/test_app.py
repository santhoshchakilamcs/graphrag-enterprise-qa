"""Tests for the website and its JSON API (app/main.py, app/graph_view.py)."""

import json
import os

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("jinja2")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
QUESTIONS = json.load(open(os.path.join(ROOT, "src", "graphrag_enterprise_qa", "questions.json")))


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("path", ["/", "/ask", "/explore", "/benchmark", "/docs"])
def test_pages_render(client, path):
    res = client.get(path)
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]


def test_static_assets(client):
    for path in ["/static/style.css", "/static/graph.js", "/static/ask.js", "/static/explore.js"]:
        assert client.get(path).status_code == 200


def test_ask_page_prefills_question(client):
    res = client.get("/ask", params={"q": "How many products are discontinued?"})
    assert 'value="How many products are discontinued?"' in res.text


def test_health(client):
    body = client.get("/api/health").json()
    assert body["nodes"] == 1047 and body["edges"] == 4799 and body["questions"] == 20
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("q", QUESTIONS, ids=[q["id"] for q in QUESTIONS])
def test_api_ask_matches_engine(client, q):
    body = client.post("/api/ask", json={"question": q["question"]}).json()
    assert body["known"] is True
    assert body["evidence"]
    assert body["intent"]
    legacy = client.post("/ask", json={"question": q["question"]}).json()
    assert legacy == {"answer": body["answer"], "evidence": body["evidence"]}


def test_subgraph_highlights_answer(client):
    body = client.post("/api/ask", json={"question": QUESTIONS[0]["question"]}).json()
    graph = body["subgraph"]
    seed = [n for n in graph["nodes"] if n["seed"]]
    assert len(seed) == 1 and seed[0]["label"] == "Beverages"
    assert [n["label"] for n in graph["nodes"] if n["highlight"]] == [body["answer"]]
    ids = {n["id"] for n in graph["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in graph["edges"])


def test_subgraph_is_capped_and_reports_hidden(client):
    body = client.post("/api/ask", json={"question": "How many orders did United Package ship?"}).json()
    graph = body["subgraph"]
    assert len(graph["nodes"]) <= 15
    assert graph["hidden"] == [{"layer": 1, "type": "Order", "shown": 14, "total": 326}]


def test_unknown_question(client):
    body = client.post("/api/ask", json={"question": "What is the weather in Paris?"}).json()
    assert body["known"] is False and body["evidence"] == [] and body["subgraph"] is None


def test_empty_question_rejected(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "   "}).status_code == 422


def test_search(client):
    hits = client.get("/api/search", params={"q": "chai"}).json()
    assert hits[0] == {"id": "Product:1", "label": "Chai", "type": "Product"}
    assert all(h["type"] != "Order" for h in client.get("/api/search", params={"q": "a"}).json())


def test_entity(client):
    body = client.get("/api/entity/Customer:ALFKI").json()
    assert body["label"] == "Alfreds Futterkiste"
    placed = [r for r in body["neighborhood"]["relations"] if r["relation"] == "PLACED"]
    assert placed[0]["total"] == 6


def test_entity_not_found(client):
    assert client.get("/api/entity/Product:99999").status_code == 404
    assert client.get("/api/entity/garbage").status_code == 404


def test_benchmark_lists_every_question(client):
    html = client.get("/benchmark").text
    for q in QUESTIONS:
        assert q["id"] in html
