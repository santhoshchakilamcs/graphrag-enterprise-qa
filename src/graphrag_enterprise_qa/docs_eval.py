"""Documents-mode evaluation: exact match + citation accuracy.

Ground truth is the answer string as written in the documents (see
questions_docs.json; every answer was verified verbatim in the
corpus text before the eval ran). Scoring:

  * Exact match: text answers compare after accent/case/punctuation
    normalisation; number answers (population, area) parse the
    value + unit and compare within the question's tolerance, so
    "123 million" and "123,000,000" count the same.
  * Citation accuracy: the cited chunk's text must actually contain
    the ground-truth answer (same comparison). A right answer with a
    wrong citation scores exact=1, citation=0; a bare generated
    sentence with no citation scores citation=0.

LLM modes answer from the same retrieved evidence chunks as the
rule-based mode (docs_llm.py): the model returns a short answer plus
"Source: [n]". The scored value is the model's own answer, not the
rule-based extraction - unlike the CSV LLM mode, where the scored
value is always the extractive graph value. That difference is
deliberate and documented in docs_mode.md: for documents, pulling
the value out of text IS the task, so the model is scored on it.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata

from .docs_ingest import build_docs_graph, graph_stats, load_documents
from .docs_qa import (UNKNOWN, DocsIndex, answer_docs_question,
                      answer_docs_question_tfidf_only)

QUESTIONS_PATH = os.path.join(os.path.dirname(__file__), "questions_docs.json")

_UNIT_MULTIPLIERS = {
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "thousand": 1_000,
    "km2": 1,
    "square kilometres": 1,
    "square kilometers": 1,
    "sq mi": 1,
}


def load_docs_questions(path: str | None = None) -> list[dict]:
    with open(path or QUESTIONS_PATH, encoding="utf-8") as f:
        return json.load(f)


def _normalize(text: str) -> str:
    """Lowercase, strip accents, drop leading 'the', collapse spaces."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().strip()
    text = re.sub(r"^the\s+", "", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(text.split())


def _parse_number(text: str) -> float | None:
    """Parse '123 million' / '7,688,287 km2' / '923,769 square kilometres'.

    Returns the value in base units (people, km2) or None.
    """
    m = re.search(r"([\d][\d.,]*)\s*(million|billion|thousand|square kilometres|square kilometers|km2|sq mi)?",
                  str(text).lower())
    if not m:
        return None
    try:
        value = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    unit = (m.group(2) or "").strip()
    return value * _UNIT_MULTIPLIERS.get(unit, 1)


def answers_match_docs(got: str, item: dict) -> bool:
    """Exact match for one question (text or number with tolerance)."""
    if got is None or got == UNKNOWN:
        return False
    expected = item["ground_truth"]
    if item["kind"] == "number":
        got_value = _parse_number(got)
        if got_value is None:
            return False
        return abs(got_value - item["value"]) <= item["value"] * item["tolerance"]
    return _normalize(got) == _normalize(expected)


def citation_contains(chunk_text: str | None, item: dict) -> bool:
    """Does the cited chunk's text actually contain the answer?"""
    if not chunk_text:
        return False
    if item["kind"] == "number":
        numbers = re.findall(r"[\d][\d.,]*\s*(?:million|billion|thousand)?",
                             chunk_text.lower())
        for num in numbers:
            value = _parse_number(num)
            if value is not None and abs(value - item["value"]) <= item["value"] * item["tolerance"]:
                return True
        return False
    return _normalize(item["ground_truth"]) in _normalize(chunk_text)


def _score_row(answer: str, citation: str | None, index: DocsIndex,
               item: dict) -> tuple[bool, bool]:
    exact = answers_match_docs(answer, item)
    chunk = index.chunk(citation) if citation else None
    cited = citation_contains(chunk["text"] if chunk else None, item)
    return exact, cited


def run_docs_eval(data_dir: str = "data_docs", llms: dict | None = None) -> dict:
    """Run rule-based + TF-IDF baseline (+ each LLM) over the questions.

    llms maps a label (e.g. "qwen-0.5b") to a loaded DocsLLM or None.
    Every mode answers from the same retrieval; only the answering
    step differs, so the comparison isolates the answering step.
    """
    documents = load_documents(data_dir)
    graph, chunks = build_docs_graph(documents)
    index = DocsIndex(graph, chunks, [d["title"] for d in documents])
    stats = graph_stats(graph)
    questions = load_docs_questions()

    results = []
    for item in questions:
        question = item["question"]
        row = {"id": item["id"], "question": question,
               "intent": item["intent"], "ground_truth": item["ground_truth"]}
        rule = answer_docs_question(question, index)
        row["rule_answer"] = rule["answer"]
        row["rule_citation"] = rule["citation"]
        row["rule_evidence"] = rule["evidence"]
        row["rule_correct"], row["rule_citation_correct"] = _score_row(
            rule["answer"], rule["citation"], index, item)
        base = answer_docs_question_tfidf_only(question, index)
        row["tfidf_answer"] = base["answer"]
        row["tfidf_citation"] = base["citation"]
        row["tfidf_correct"], row["tfidf_citation_correct"] = _score_row(
            base["answer"], base["citation"], index, item)
        if llms:
            from .docs_llm import answer_with_llm
            for label, llm in llms.items():
                if llm is None:
                    row[f"{label}_answer"] = None
                    row[f"{label}_correct"] = False
                    row[f"{label}_citation_correct"] = False
                    row[f"{label}_citation"] = None
                    row[f"{label}_raw"] = None
                    continue
                out = answer_with_llm(question, index, llm)
                row[f"{label}_answer"] = out["answer"]
                row[f"{label}_citation"] = out["citation"]
                row[f"{label}_raw"] = out["raw"]
                row[f"{label}_correct"], row[f"{label}_citation_correct"] = _score_row(
                    out["answer"], out["citation"], index, item)
        results.append(row)

    total = len(results)
    summary: dict = {
        "n_questions": total,
        "corpus": {"n_documents": len(documents),
                   "n_chunks": len(chunks),
                   "graph_stats": stats},
        "rule_correct": sum(r["rule_correct"] for r in results),
        "rule_citation_correct": sum(r["rule_citation_correct"] for r in results),
        "tfidf_correct": sum(r["tfidf_correct"] for r in results),
        "tfidf_citation_correct": sum(r["tfidf_citation_correct"] for r in results),
        "results": results,
    }
    summary["rule_accuracy"] = summary["rule_correct"] / total if total else 0.0
    summary["rule_citation_accuracy"] = summary["rule_citation_correct"] / total if total else 0.0
    summary["tfidf_accuracy"] = summary["tfidf_correct"] / total if total else 0.0
    summary["tfidf_citation_accuracy"] = summary["tfidf_citation_correct"] / total if total else 0.0
    if llms:
        summary["llm_models"] = {}
        for label, llm in llms.items():
            if llm is None:
                summary["llm_models"][label] = {"loaded": False}
                continue
            correct = sum(r.get(f"{label}_correct", False) for r in results)
            cited = sum(r.get(f"{label}_citation_correct", False) for r in results)
            summary["llm_models"][label] = {
                "loaded": True,
                "model_name": llm.model_name,
                "correct": correct,
                "accuracy": correct / total if total else 0.0,
                "citation_correct": cited,
                "citation_accuracy": cited / total if total else 0.0,
            }
    return summary
