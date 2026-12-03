"""Scoring for papers mode: exact answer + citation accuracy.

Kinds:
- text: normalized string equality. A paper-title answer also counts
  as cited when the cited chunk comes from that paper, and a method
  answer when the chunk comes from the paper that introduced it.
- number: the parsed number within tolerance (5% by default) of the
  ground-truth value. A count question (p19) is cited when the cited
  chunk names the method being counted.
- compare: "Winner by N.N points" - the winner must match and the
  difference must be within 5% of the ground-truth difference. The
  cited chunk must contain both compared values.
- set: the set of titles (split on ";") must match exactly. The cited
  chunk must name the method being cited or be from one of the
  listed papers.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata

from .papers_ingest import build_papers_graph, graph_stats, load_papers
from .papers_qa import (PapersIndex, answer_papers_question,
                        answer_papers_question_tfidf_only)

QUESTIONS_PATH = os.path.join(os.path.dirname(__file__),
                              "questions_papers.json")
UNKNOWN = "I don't know"


def load_papers_questions(path: str | None = None) -> list[dict]:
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
    """First plain number in the text, or None."""
    m = re.search(r"([\d][\d,]*(?:\.\d+)?)", str(text))
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _numbers_in(text: str) -> list[float]:
    out = []
    for m in re.finditer(r"[\d][\d,]*(?:\.\d+)?", str(text)):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            continue
    return out


def _parse_compare(text: str) -> tuple[str | None, float | None]:
    """'Winner by N.N points' -> (winner, difference)."""
    m = re.search(r"(.+?)\s+by\s+([\d][\d,]*(?:\.\d+)?)\s*points?",
                  str(text), re.I)
    if not m:
        return None, None
    try:
        return m.group(1).strip(), float(m.group(2).replace(",", ""))
    except ValueError:
        return m.group(1).strip(), None


def answers_match_papers(got: str, item: dict) -> bool:
    """Exact match for one papers question."""
    if got is None or got == UNKNOWN:
        return False
    expected = item["ground_truth"]
    kind = item["kind"]
    if kind == "number":
        got_value = _parse_number(got)
        if got_value is None:
            return False
        tol = item.get("tolerance", 0.05)
        return abs(got_value - item["value"]) <= abs(item["value"]) * tol
    if kind == "compare":
        got_winner, got_diff = _parse_compare(got)
        exp_winner, exp_diff = _parse_compare(expected)
        if got_winner is None or exp_winner is None:
            return _normalize(got) == _normalize(expected)
        if _normalize(got_winner) != _normalize(exp_winner):
            return False
        if got_diff is None or exp_diff is None:
            return False
        return abs(got_diff - exp_diff) <= abs(exp_diff) * 0.05
    if kind == "set":
        got_set = {_normalize(s) for s in str(got).split(";") if s.strip()}
        exp_set = {_normalize(s) for s in str(expected).split(";")
                   if s.strip()}
        return got_set == exp_set and len(got_set) > 0
    return _normalize(got) == _normalize(expected)


def citation_contains_papers(chunk: dict | None, item: dict,
                             index=None) -> bool:
    """Does the cited chunk actually support the ground-truth answer?"""
    if not chunk:
        return False
    text = chunk["text"]
    norm_text = _normalize(text)
    kind = item["kind"]
    gt = item["ground_truth"]
    if kind == "text":
        if _normalize(gt) in norm_text:
            return True
        # A chunk from the answer paper supports a paper-title answer.
        if chunk.get("title") == gt:
            return True
        # A chunk from the paper that introduced the method supports
        # a method-name answer.
        if index is not None:
            pid = index.paper_id_for_method(gt)
            if pid and chunk.get("title") == index.title_for_paper(pid):
                return True
        return False
    if kind == "number":
        if "count_of" in item:
            # A count has no single chunk holding the number; the
            # cited chunk must name the method being counted.
            return _normalize(item["count_of"]) in norm_text
        nums = _numbers_in(text)
        for v in nums:
            if abs(v - item["value"]) <= abs(item["value"]) * item.get(
                    "tolerance", 0.05):
                return True
        # A computed difference (p11): the chunk must hold both
        # source margins.
        vals = item.get("citation_values") or []
        return bool(vals) and all(
            any(abs(v - x) <= 0.051 for v in nums) for x in vals)
    if kind == "compare":
        nums = _numbers_in(text)
        vals = item.get("citation_values") or []
        return bool(vals) and all(
            any(abs(v - x) <= 0.051 for v in nums) for x in vals)
    if kind == "set":
        members = {_normalize(s) for s in str(gt).split(";") if s.strip()}
        if any(m in norm_text for m in members):
            return True
        if _normalize(chunk.get("title", "")) in members:
            return True
        return _normalize(item.get("method", "")) in norm_text
    return False


def _score_row(answer: str, citation: str | None, index: PapersIndex,
               item: dict) -> tuple[bool, bool]:
    exact = answers_match_papers(answer, item)
    chunk = index.chunk(citation) if citation else None
    cited = citation_contains_papers(chunk, item, index)
    return exact, cited


def run_papers_eval(data_dir: str = "data_papers", llms: dict | None = None) -> dict:
    """Run rule-based + TF-IDF baseline (+ each LLM) over the questions.

    llms maps a label (e.g. "qwen-0.5b") to a loaded PapersLLM or None.
    Every mode answers from the same retrieval; only the answering
    step differs, so the comparison isolates the answering step.
    """
    papers = load_papers(data_dir)
    graph, chunks, facts = build_papers_graph(papers)
    index = PapersIndex(graph, chunks, facts, papers)
    stats = graph_stats(graph)
    questions = load_papers_questions()

    results = []
    for item in questions:
        row = {"id": item["id"], "question": item["question"],
               "intent": item["intent"], "kind": item["kind"],
               "ground_truth": item["ground_truth"]}
        rule = answer_papers_question(item, index)
        row["rule_answer"] = rule["answer"]
        row["rule_citation"] = rule["citation"]
        row["rule_evidence"] = rule["evidence"]
        row["rule_correct"], row["rule_citation_correct"] = _score_row(
            rule["answer"], rule["citation"], index, item)
        base = answer_papers_question_tfidf_only(item, index)
        row["tfidf_answer"] = base["answer"]
        row["tfidf_citation"] = base["citation"]
        row["tfidf_correct"], row["tfidf_citation_correct"] = _score_row(
            base["answer"], base["citation"], index, item)
        if llms:
            from .papers_llm import answer_with_llm
            for label, llm in llms.items():
                if llm is None:
                    row[f"{label}_answer"] = None
                    row[f"{label}_correct"] = False
                    row[f"{label}_citation_correct"] = False
                    row[f"{label}_citation"] = None
                    row[f"{label}_raw"] = None
                    continue
                out = answer_with_llm(item, index, llm)
                row[f"{label}_answer"] = out["answer"]
                row[f"{label}_citation"] = out["citation"]
                row[f"{label}_raw"] = out["raw"]
                row[f"{label}_correct"], row[f"{label}_citation_correct"] = _score_row(
                    out["answer"], out["citation"], index, item)
        results.append(row)

    total = len(results)
    summary: dict = {
        "n_questions": total,
        "corpus": {"n_papers": len(papers),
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
