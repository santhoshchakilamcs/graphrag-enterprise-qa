"""Rule-based QA over the AI research papers corpus (papers mode).

The questions in questions_papers.json are tough, indirect, and
graph-reasoning: identify-the-paper from a description, two-hop
citation lineage, numeric comparisons with arithmetic, dataset
exclusion, best-pick by reported score, and citation chains. Every
answer is computed from the paper graph (papers_ingest) and cites the
chunk(s) the facts came from; "I don't know" when the facts are not
found.

The question records carry slots (method, dataset, metric, paper,
year, ...) in the same style as questions_docs.json carries
"country": the slots name the entities the question is about, and the
solver reasons over the graph from them. The LLM modes get only the
question text (see papers_llm.py).
"""

from __future__ import annotations

import re

from .docs_ingest import build_tfidf, tfidf_search
from .papers_ingest import METHODS, _parse_table_segment, _word_boundary_match

UNKNOWN = "I don't know"


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


class PapersIndex:
    """The built papers graph + retrieval structures, held together."""

    def __init__(self, graph, chunks, facts, papers):
        self.graph = graph
        self.chunks = chunks
        self.facts = facts
        self.papers = papers
        self.vectorizer, self.matrix, self._cos = build_tfidf(chunks)
        self._chunk_by_id = {c["chunk_id"]: c for c in chunks}
        self._paper_by_id = {p["id"]: p for p in papers}
        self._title_by_id = {p["id"]: p["title"] for p in papers}
        self._id_by_title = {_norm(p["title"]): p["id"] for p in papers}
        # Method name (lowercased) -> arXiv id of the paper that
        # introduced it. A method name is unique to its paper here.
        self._paper_by_method: dict[str, str] = {}
        for pid, methods in METHODS.items():
            for m in methods:
                self._paper_by_method.setdefault(_norm(m), pid)

    def chunk(self, chunk_id: str) -> dict | None:
        return self._chunk_by_id.get(chunk_id)

    def paper_id_for_method(self, method: str) -> str | None:
        """arXiv id of the paper that introduced a method, if in-corpus."""
        return self._paper_by_method.get(_norm(method))

    def paper_id_for_title(self, title: str) -> str | None:
        return self._id_by_title.get(_norm(title))

    def title_for_paper(self, paper_id: str) -> str | None:
        return self._title_by_id.get(paper_id)

    def chunks_of(self, paper_id: str) -> list[dict]:
        # Chunk "doc" is the arXiv id; "title" is the paper title.
        return [c for c in self.chunks if c["doc"] == paper_id]


# ---------------------------------------------------------------------------
# Chunk finders: the citation for an answer is the chunk the fact came
# from, not a chunk that merely mentions the answer.
# ---------------------------------------------------------------------------

def _find_chunk(chunks: list[dict], *needles: str,
                table: bool = False, references: bool = False,
                result_section: bool = False) -> dict | None:
    # References first when asked: a reference line is the cleanest
    # proof a paper cites another. Some papers have no References
    # section in the ar5iv text (HippoRAG), so fall back to any chunk
    # containing the needle (usually a body mention).
    ordered = chunks
    if references:
        ref_chunks = [c for c in chunks
                      if "references" in c["section"].lower()]
        if ref_chunks:
            ordered = ref_chunks + [c for c in chunks
                                    if c not in ref_chunks]
    for c in ordered:
        text = c["text"]
        if table and "[table]" not in text.lower():
            continue
        if result_section and c["section"].lower() not in (
                "abstract",) and not any(
                k in c["section"].lower() for k in
                ("experiment", "result", "evaluation", "benchmark",
                 "ablation", "comparison", "analysis", "conclusion")):
            continue
        # Word-boundary matching: a bare substring match lets "rag"
        # hit "storage" and "CRAG" hit "Self-CRAG".
        if all(_word_boundary_match(n, text) for n in needles):
            return c
    return None


def _result_value(facts: dict, paper_id: str, method: str, dataset: str,
                  metric: str, block: str | None = None) -> float | None:
    """Value of one absolute table triple, if the paper reports it."""
    for r in facts.get(paper_id, {}).get("results", []):
        if r["kind"] != "absolute":
            continue
        if r["dataset"] != dataset or r["metric"] != metric:
            continue
        # Table triples record the base-model group under "group";
        # the questions call it "block".
        if block is not None and (r.get("block") or r.get("group")) != block:
            continue
        if _norm(r["method"]) == _norm(method):
            return r["value"]
    return None


def _margin_value(facts: dict, paper_id: str, method: str, baseline: str,
                  dataset: str) -> float | None:
    for r in facts.get(paper_id, {}).get("results", []):
        if r["kind"] != "margin":
            continue
        if (r["dataset"] == dataset and _norm(r["method"]) == _norm(method)
                and _norm(r["baseline"]) == _norm(baseline)):
            return r["value"]
    return None


# ---------------------------------------------------------------------------
# Evidence gathering: one function per intent. Each returns a dict with
# the looked-up facts plus the evidence chunks; the solver formats the
# answer from the facts, the LLM retrieval takes the chunks.
# ---------------------------------------------------------------------------

def _gather_identify(item: dict, index: PapersIndex) -> dict:
    facts = index.facts
    if "value" in item:  # p01: cites method + reports (dataset, metric, value)
        cited_pid = index.paper_id_for_method(item["method"])
        cands = []
        for pid, f in facts.items():
            if cited_pid not in f["cites"]:
                continue
            own = METHODS.get(pid, [None])[0]
            for r in f["results"]:
                if (r["kind"] == "absolute" and r["dataset"] == item["dataset"]
                        and r["metric"] == item["metric"]
                        and r["value"] == item["value"]
                        and own and _norm(own) in _norm(r["method"])):
                    cands.append(pid)
        if len(cands) != 1:
            return {"cands": cands}
        pid = cands[0]
        table = _find_chunk(index.chunks_of(pid), str(item["value"]),
                            item["dataset"], table=True)
        ref = _find_chunk(index.chunks_of(pid), item["method"],
                          references=True)
        ev = [c for c in (table, ref) if c]
        return {"cands": cands, "paper_id": pid, "evidence": ev,
                "citation": table["chunk_id"] if table else None}
    if "margin" in item:  # p02: cites method + margin triple
        cited_pid = index.paper_id_for_method(item["method"])
        cands = []
        for pid, f in facts.items():
            if cited_pid not in f["cites"]:
                continue
            if _margin_value(facts, pid, METHODS.get(pid, [""])[0],
                             item["baseline"], item["dataset"]) == item["margin"]:
                cands.append(pid)
        if len(cands) != 1:
            return {"cands": cands}
        pid = cands[0]
        sent = _find_chunk(index.chunks_of(pid), str(item["margin"]),
                           item["dataset"])
        return {"cands": cands, "paper_id": pid,
                "evidence": [sent] if sent else [],
                "citation": sent["chunk_id"] if sent else None}
    # p03 / p04: cites every listed method (+ dataset / year filter)
    cited = [index.paper_id_for_method(m) for m in item["methods"]]
    cands = [pid for pid, f in facts.items()
             if all(c and c in f["cites"] for c in cited)]
    if "dataset" in item:
        cands = [p for p in cands
                 if item["dataset"] in facts[p]["datasets"]]
    if "year" in item:
        cands = [p for p in cands
                 if index._paper_by_id[p]["year"] == item["year"]]
    if len(cands) != 1:
        return {"cands": cands}
    pid = cands[0]
    if "dataset" in item:
        cite = _find_chunk(index.chunks_of(pid), item["dataset"],
                           result_section=True)
    else:
        cite = _find_chunk(index.chunks_of(pid), item["methods"][1],
                           references=True)
    return {"cands": cands, "paper_id": pid,
            "evidence": [cite] if cite else [],
            "citation": cite["chunk_id"] if cite else None}


def _gather_lineage(item: dict, index: PapersIndex) -> dict:
    if "title_phrase" in item:  # p05/p06/p07: cited paper by year + title words
        src_pid = index.paper_id_for_method(item["paper"])
        words = [w for w in item["title_phrase"].lower().split() if len(w) > 2]
        cands = []
        for cid in index.facts.get(src_pid, {}).get("cites", []):
            paper = index._paper_by_id.get(cid)
            if not paper or paper["year"] != item["year"]:
                continue
            if all(w in paper["title"].lower() for w in words):
                cands.append(cid)
        if len(cands) != 1:
            return {"cands": cands}
        cid = cands[0]
        # Cite by the title phrase, not the method name: the method
        # name alone also matches body mentions and, for a short name
        # like "RAG", matches inside other words. The reference line
        # holds the full title, which is what the citation check
        # needs.
        ref = _find_chunk(index.chunks_of(src_pid), item["title_phrase"],
                          references=True)
        first = index.chunks_of(cid)[0] if index.chunks_of(cid) else None
        ev = [c for c in (ref, first) if c]
        return {"cands": cands, "paper_id": cid, "evidence": ev,
                "citation": ref["chunk_id"] if ref else None}
    # p08: dataset in method_a's set but not method_b's set
    pid_a = index.paper_id_for_method(item["method_a"])
    pid_b = index.paper_id_for_method(item["method_b"])
    diff = (index.facts.get(pid_a, {}).get("datasets", set())
            - index.facts.get(pid_b, {}).get("datasets", set()))
    if len(diff) != 1:
        return {"diff": sorted(diff)}
    dataset = sorted(diff)[0]
    cite = _find_chunk(index.chunks_of(pid_a), dataset, result_section=True)
    return {"diff": sorted(diff), "dataset": dataset,
            "evidence": [cite] if cite else [],
            "citation": cite["chunk_id"] if cite else None}


def _gather_compare(item: dict, index: PapersIndex) -> dict:
    pid = index.paper_id_for_method(item["paper"])
    v_a = _result_value(index.facts, pid, item["method_a"],
                        item["dataset"], item["metric"],
                        item.get("block"))
    v_b = _result_value(index.facts, pid, item["method_b"],
                        item["dataset"], item["metric"],
                        item.get("block"))
    table = None
    if v_a is not None and v_b is not None:
        table = _find_chunk(index.chunks_of(pid), str(v_a), str(v_b),
                            table=True)
    return {"paper_id": pid, "value_a": v_a, "value_b": v_b,
            "evidence": [table] if table else [],
            "citation": table["chunk_id"] if table else None}


def _gather_margin_diff(item: dict, index: PapersIndex) -> dict:
    pid = index.paper_id_for_method(item["paper"])
    m_a = _margin_value(index.facts, pid, item["margin_a"]["method"],
                        item["margin_a"]["baseline"], item["dataset"])
    m_b = _margin_value(index.facts, pid, item["margin_b"]["method"],
                        item["margin_b"]["baseline"], item["dataset"])
    cite = None
    if m_a is not None and m_b is not None:
        cite = _find_chunk(index.chunks_of(pid), str(m_a), str(m_b))
    return {"paper_id": pid, "margin_a": m_a, "margin_b": m_b,
            "evidence": [cite] if cite else [],
            "citation": cite["chunk_id"] if cite else None}


def _gather_exclusion(item: dict, index: PapersIndex) -> dict:
    yes = set(item.get("datasets_yes") or [item["dataset_yes"]])
    no = item["dataset_no"]
    cands = []
    for pid, methods in METHODS.items():
        ds = index.facts.get(pid, {}).get("datasets", set())
        if not yes <= ds or no in ds:
            continue
        if "year" in item and index._paper_by_id[pid]["year"] != item["year"]:
            continue
        cands.append(pid)
    if len(cands) != 1:
        return {"cands": cands}
    pid = cands[0]
    method = methods[0] if (methods := METHODS.get(pid)) else None
    cite = _find_chunk(index.chunks_of(pid), sorted(yes)[0],
                       result_section=True)
    return {"cands": cands, "paper_id": pid, "method": method,
            "evidence": [cite] if cite else [],
            "citation": cite["chunk_id"] if cite else None}


def _gather_best_pick(item: dict, index: PapersIndex) -> dict:
    pid = index.paper_id_for_method(item["paper"])
    rows = [r for r in index.facts.get(pid, {}).get("results", [])
            if r["kind"] == "absolute" and r["dataset"] == item["dataset"]
            and r["metric"] == item["metric"]
            and (item.get("block") is None
                 or (r.get("block") or r.get("group")) == item["block"])]
    if not rows:
        return {"rows": rows}
    best = max(rows, key=lambda r: r["value"])
    table = _find_chunk(index.chunks_of(pid), str(best["value"]), table=True)
    return {"rows": rows, "best": best,
            "evidence": [table] if table else [],
            "citation": table["chunk_id"] if table else None}


def _gather_cites_who(item: dict, index: PapersIndex) -> dict:
    pid = index.paper_id_for_method(item["method"])
    cited_by = index.facts.get(pid, {}).get("cited_by", [])
    if "year" in item:  # p20: titles of the citing papers
        titles = sorted(index._title_by_id[c] for c in cited_by
                        if index._paper_by_id[c]["year"] == item["year"])
        ev = []
        for c in cited_by:
            if index._paper_by_id[c]["year"] != item["year"]:
                continue
            ref = _find_chunk(index.chunks_of(c), item["method"],
                              references=True)
            if ref:
                ev.append(ref)
        return {"titles": titles, "evidence": ev,
                "citation": ev[0]["chunk_id"] if ev else None}
    # p19: count
    ev = []
    for c in sorted(cited_by)[:3]:
        ref = _find_chunk(index.chunks_of(c), item["method"],
                          references=True)
        if ref:
            ev.append(ref)
    return {"count": len(cited_by), "evidence": ev,
            "citation": ev[0]["chunk_id"] if ev else None}


_GATHER = {
    "identify_paper": _gather_identify,
    "lineage": _gather_lineage,
    "compare_numbers": _gather_compare,
    "exclusion": _gather_exclusion,
    "best_pick": _gather_best_pick,
    "cites_who": _gather_cites_who,
}


def retrieve_papers_evidence(item: dict, index: PapersIndex,
                             top_k: int = 8) -> list[dict]:
    """Chunks covering every fact the question needs (per paper/fact).

    Used by the LLM modes: they read these chunks and compose the
    answer themselves. The rule-based solver uses the same gathering
    (see _gather_*), so the comparison isolates the answering step.
    """
    if item["intent"] == "compare_numbers" and "margin_a" in item:
        g = _gather_margin_diff(item, index)
    else:
        g = _GATHER[item["intent"]](item, index)
    return g.get("evidence", [])[:top_k]


def answer_papers_question(item: dict, index: PapersIndex) -> dict:
    """Rule-based papers QA: (answer, citation, evidence chunks)."""
    intent = item["intent"]
    if intent == "compare_numbers" and "margin_a" in item:
        g = _gather_margin_diff(item, index)
        if g["margin_a"] is None or g["margin_b"] is None:
            return {"answer": UNKNOWN, "citation": None, "evidence": [],
                    "intent": intent}
        diff = round(abs(g["margin_b"] - g["margin_a"]), 1)
        return {"answer": f"{diff:.1f} points", "citation": g["citation"],
                "evidence": [c["chunk_id"] for c in g["evidence"]],
                "intent": intent}
    g = _GATHER[intent](item, index)
    if intent == "identify_paper":
        if len(g.get("cands", [])) != 1:
            return {"answer": UNKNOWN, "citation": None, "evidence": [],
                    "intent": intent}
        return {"answer": index.title_for_paper(g["paper_id"]),
                "citation": g["citation"],
                "evidence": [c["chunk_id"] for c in g["evidence"]],
                "intent": intent}
    if intent == "lineage":
        if "title_phrase" in item:
            if len(g.get("cands", [])) != 1:
                return {"answer": UNKNOWN, "citation": None, "evidence": [],
                        "intent": intent}
            return {"answer": index.title_for_paper(g["paper_id"]),
                    "citation": g["citation"],
                    "evidence": [c["chunk_id"] for c in g["evidence"]],
                    "intent": intent}
        if len(g.get("diff", [])) != 1:
            return {"answer": UNKNOWN, "citation": None, "evidence": [],
                    "intent": intent}
        return {"answer": g["dataset"], "citation": g["citation"],
                "evidence": [c["chunk_id"] for c in g["evidence"]],
                "intent": intent}
    if intent == "compare_numbers":
        if g["value_a"] is None or g["value_b"] is None:
            return {"answer": UNKNOWN, "citation": None, "evidence": [],
                    "intent": intent}
        diff = round(abs(g["value_a"] - g["value_b"]), 1)
        winner = (item["method_a"] if g["value_a"] > g["value_b"]
                  else item["method_b"])
        return {"answer": f"{winner} by {diff:.1f} points",
                "citation": g["citation"],
                "evidence": [c["chunk_id"] for c in g["evidence"]],
                "intent": intent}
    if intent == "exclusion":
        if len(g.get("cands", [])) != 1:
            return {"answer": UNKNOWN, "citation": None, "evidence": [],
                    "intent": intent}
        return {"answer": g["method"], "citation": g["citation"],
                "evidence": [c["chunk_id"] for c in g["evidence"]],
                "intent": intent}
    if intent == "best_pick":
        if not g.get("rows"):
            return {"answer": UNKNOWN, "citation": None, "evidence": [],
                    "intent": intent}
        return {"answer": g["best"]["method"], "citation": g["citation"],
                "evidence": [c["chunk_id"] for c in g["evidence"]],
                "intent": intent}
    if intent == "cites_who":
        if "year" in item:
            return {"answer": "; ".join(g["titles"]), "citation": g["citation"],
                    "evidence": [c["chunk_id"] for c in g["evidence"]],
                    "intent": intent}
        return {"answer": str(g["count"]), "citation": g["citation"],
                "evidence": [c["chunk_id"] for c in g["evidence"]],
                "intent": intent}
    return {"answer": UNKNOWN, "citation": None, "evidence": [],
            "intent": intent}


def answer_papers_question_tfidf_only(item: dict, index: PapersIndex) -> dict:
    """TF-IDF-only baseline: one retrieval step, no graph reasoning.

    The baseline may answer only the numeric questions, by parsing the
    table out of the top TF-IDF chunks. Multi-hop questions (identify,
    lineage, exclusion, cites) cannot be answered from a single chunk,
    so the baseline says "I don't know" for them. That is the point of
    the baseline: it shows what plain retrieval can and cannot do.
    """
    ranked = tfidf_search(item["question"], index.chunks, index.vectorizer,
                          index.matrix, index._cos, top_k=10)
    chunks = [c for c, _ in ranked]
    if item["intent"] == "compare_numbers" and "margin_a" in item:
        return {"answer": UNKNOWN, "citation": None, "evidence": [],
                "intent": item["intent"]}
    if item["intent"] in ("compare_numbers", "best_pick"):
        # Parse tables out of every retrieved chunk; the table chunk
        # itself is usually rank 5-10, not top 3, because a flattened
        # table is mostly numbers.
        rows = []
        table_chunk = None
        for c in chunks:
            for m in re.finditer(r"\[TABLE\] ([^\[]*)", c["text"]):
                parsed = _parse_table_segment(m.group(1))
                if parsed:
                    rows.extend(parsed)
                    if table_chunk is None:
                        table_chunk = c["chunk_id"]
        rows = [r for r in rows
                if r["dataset"] == item["dataset"]
                and r["metric"] == item["metric"]
                and (item.get("block") is None
                     or (r.get("block") or r.get("group")) == item["block"])]
        cite = table_chunk
        if item["intent"] == "compare_numbers":
            va = next((r["value"] for r in rows
                       if _norm(r["method"]) == _norm(item["method_a"])), None)
            vb = next((r["value"] for r in rows
                       if _norm(r["method"]) == _norm(item["method_b"])), None)
            if va is None or vb is None:
                return {"answer": UNKNOWN, "citation": None, "evidence": [],
                        "intent": item["intent"]}
            diff = round(abs(va - vb), 1)
            winner = item["method_a"] if va > vb else item["method_b"]
            return {"answer": f"{winner} by {diff:.1f} points",
                    "citation": cite,
                    "evidence": [c["chunk_id"] for c in chunks],
                    "intent": item["intent"]}
        if not rows:
            return {"answer": UNKNOWN, "citation": None, "evidence": [],
                    "intent": item["intent"]}
        best = max(rows, key=lambda r: r["value"])
        return {"answer": best["method"], "citation": cite,
                "evidence": [c["chunk_id"] for c in chunks],
                "intent": item["intent"]}
    return {"answer": UNKNOWN, "citation": None, "evidence": [],
            "intent": item["intent"]}
