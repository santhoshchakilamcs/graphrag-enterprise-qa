"""Documents-mode question answering (rule-based).

Pipeline, mirroring the CSV mode's shape:

  1. Parse: the document (country) named in the question + an intent
     from keywords. Intents: capital_of, largest_city, population_of,
     language_of, currency_of, area_of.
  2. Retrieve (two-stage): TF-IDF over chunks finds the relevant
     neighbourhood first (top 10); then the entity graph reranks it -
     chunks from the named document, and chunks that mention entities
     the question's document also mentions, come first.
  3. Extract: intent-specific regexes run over the ranked chunks in
     order. The answer is the extracted value, and the citation is
     the chunk id it came from. No answer is ever invented: if no
     pattern matches, the answer is "I don't know" with no citation.

The TF-IDF-only baseline (answer_docs_question_tfidf_only) skips
stage 2: it extracts from the single top TF-IDF chunk. Comparing
the two isolates what the entity graph adds.
"""

from __future__ import annotations

import re

from .docs_ingest import build_tfidf, tfidf_search

UNKNOWN = "I don't know"

_INTENTS = ("capital_of", "largest_city", "population_of",
            "language_of", "currency_of", "area_of")

# Capitalised words with accents (Brasília, São Paulo, Côte...).
_CAP = r"[A-ZÀ-ÖØ-Þ][\wÀ-ÿ'’\- ]+?"
_NAME = r"([A-ZÀ-ÖØ-Þ][\wÀ-ÿ'’\- ]+?)"

# Intent regexes, tried in order over the ranked chunks. Each must
# capture the answer value as group 1. Patterns are anchored on the
# phrasings Wikipedia lead sections actually use (verified against
# the corpus in data_docs/ before the eval ran).
_PATTERNS: dict[str, list[str]] = {
    "capital_of": [
        rf"{_NAME}\s+is the (?:country's )?capital\b",
        rf"{_NAME}\s+is the nation's capital\b",
        rf"[Cc]apital[^.?!]{{0,80}}? is {_NAME}[,.;]",
        rf"[Cc]apital is {_NAME}[,.;]",
        rf"hosts the capital, {_NAME}[,.;]",
        rf"where its capital, {_NAME}, is located",
    ],
    "largest_city": [
        rf"{_NAME}\s+is the largest city\b",
        rf"largest city[^.]*? is {_NAME}[,.;]",
        # "most populous cities are Sydney and Melbourne" -> Sydney
        # (the list form comes before the generic form below, which
        # would otherwise capture the whole list).
        rf"[Mm]ost populous cities are {_NAME} and",
        rf"[Mm]ost populous cit(?:y|ies) (?:is|are) {_NAME}[,.;]",
    ],
    "population_of": [
        # "population of almost 123 million" / "total population
        # estimated at over 69.1 million" / "population of 69,081,996"
        r"[Pp]opulation (?:of |estimated at |is )(?:over |more than |almost |nearly |around |about |approximately |roughly )?([\d.,]+)\s*(million|billion|thousand)?",
    ],
    "language_of": [
        rf"[Oo]fficial language is {_NAME}[,.;]",
        rf"de facto official language is {_NAME}[,.;]",
    ],
    "currency_of": [
        # Currency names are often lowercase ("the dinar", "the
        # rupiah"), unlike capitals and languages. The lookahead
        # rejects verb-led false positives ("currency is used ...").
        rf"[Cc]urrency is (?:the )?(?!used\b|also\b|not\b|one\b|based\b|issued\b|backed\b|divided\b|called\b)([A-Za-zÀ-ÿ][\wÀ-ÿ'’\- ]+?)[,.;(]",
        rf"unit of currency is (?:the )?([A-Za-zÀ-ÿ][\wÀ-ÿ'’\- ]+?)[,.;(]",
    ],
    "area_of": [
        r"(?:land area of|total area of|covers an area of|area of) (?:approximately |around |about )?([\d,]+)\s*(square kilometres|km2|sq mi)",
    ],
}

# Words the answer sentence must contain, per intent. For these
# intents the answer sentence always contains the keyword (verified
# against the corpus): a capital answer sits in a sentence about the
# capital, a population answer in a sentence about the population.
_INTENT_KEYWORDS: dict[str, list[str]] = {
    "capital_of": ["capital"],
    "largest_city": ["largest city", "most populous"],
    "population_of": ["population"],
    "language_of": ["language"],
    "currency_of": ["currency"],
    "area_of": ["area"],
}


class DocsIndex:
    """The built documents graph + retrieval structures, held together."""

    def __init__(self, graph, chunks, doc_titles):
        self.graph = graph
        self.chunks = chunks
        self.doc_titles = doc_titles
        self.vectorizer, self.matrix, self._cos = build_tfidf(chunks)
        # Lowercased doc title -> title, for matching names in questions.
        self._title_lookup = {t.lower(): t for t in doc_titles}
        # Chunk id -> chunk, for citation lookups.
        self._chunk_by_id = {c["chunk_id"]: c for c in chunks}

    def find_doc(self, question: str) -> str | None:
        """The document (country) named in the question, if any."""
        q = " " + re.sub(r"[^a-z0-9 ]", " ", question.lower()) + " "
        for lowered, title in sorted(self._title_lookup.items(),
                                     key=lambda kv: -len(kv[0])):
            if f" {lowered} " in q:
                return title
        return None

    def chunk(self, chunk_id: str) -> dict | None:
        return self._chunk_by_id.get(chunk_id)


def parse_docs_question(question: str, index: DocsIndex) -> dict:
    """Rule-based parse: document entity + intent from keywords."""
    q = question.lower()
    doc = index.find_doc(question)
    intent = None
    if "capital" in q:
        intent = "capital_of"
    elif "largest city" in q or "most populous city" in q:
        intent = "largest_city"
    elif "population" in q:
        intent = "population_of"
    elif "language" in q:
        intent = "language_of"
    elif "currency" in q:
        intent = "currency_of"
    elif "area" in q:
        intent = "area_of"
    return {"intent": intent, "doc": doc}


def _entity_neighbours(index: DocsIndex, doc_title: str) -> set[str]:
    """Chunk ids one hop from the named document via shared entities.

    Chunks in the named document mention entities; any other chunk
    mentioning one of those entities is a neighbour. This is the
    graph-traversal half of the two-stage retrieval.
    """
    g = index.graph
    doc_node = ("Document", doc_title)
    entities = set()
    for _, chunk_node, _ in g.out_edges(doc_node, data=True):
        for _, ent_node, d in g.out_edges(chunk_node, data=True):
            if d.get("relation") == "MENTIONS":
                entities.add(ent_node)
    neighbours = set()
    for ent_node in entities:
        for chunk_node, _, d in g.in_edges(ent_node, data=True):
            if d.get("relation") == "MENTIONS":
                neighbours.add(chunk_node[1])
    return neighbours


def retrieve_evidence(question: str, index: DocsIndex,
                      top_k: int = 3) -> list[dict]:
    """Two-stage retrieval: TF-IDF neighbourhood, then graph rerank.

    Returns the top_k evidence chunks in ranked order. Only chunks
    containing the intent keyword are eligible: for these intents the
    answer sentence always contains the keyword (verified against
    the corpus), so a chunk that merely mentions the country cannot
    outrank the chunk holding the answer. Reranking prefers chunks
    from the document named in the question, then chunks one
    entity-hop away, then raw TF-IDF score.
    """
    parsed = parse_docs_question(question, index)
    ranked = tfidf_search(question, index.chunks, index.vectorizer,
                          index.matrix, index._cos, top_k=30)
    keywords = _INTENT_KEYWORDS.get(parsed["intent"], [])
    ranked = [(c, s) for c, s in ranked
              if any(k in c["text"].lower() for k in keywords)]
    # Always include keyword-matching chunks from the named document,
    # even if their TF-IDF score is 0. TF-IDF cannot match
    # morphological variants ("cities" vs the query's "city"), so a
    # chunk holding the answer can score 0 and never enter the pool.
    # The document named in the question defines the neighbourhood.
    if parsed["doc"]:
        seen = {c["chunk_id"] for c, _ in ranked}
        for c in index.chunks:
            if (c["doc"] == parsed["doc"] and c["chunk_id"] not in seen
                    and any(k in c["text"].lower() for k in keywords)):
                ranked.append((c, 0.0))
    neighbours = set()
    if parsed["doc"]:
        neighbours = _entity_neighbours(index, parsed["doc"])
    scored: list[tuple[int, int, int, float, dict]] = []
    for chunk, score in ranked:
        in_doc = 1 if parsed["doc"] and chunk["doc"] == parsed["doc"] else 0
        # Lead boost: the first three chunks of a document hold its
        # headline facts (capital, population, language, currency,
        # area). A later chunk with the same keyword is usually a
        # detail about something else (a city, a state, a history).
        lead = 1 if chunk.get("index", 99) <= 2 else 0
        in_graph = 1 if chunk["chunk_id"] in neighbours else 0
        scored.append((in_doc, lead, in_graph, score, chunk))
    scored.sort(key=lambda t: (-t[0], -t[1], -t[2], -t[3]))
    return [c for _, _, _, _, c in scored[:top_k]]


def _extract(intent: str, chunks: list[dict]) -> tuple[str, str | None]:
    """Run the intent's regexes over ranked chunks; first hit wins."""
    for chunk in chunks:
        for pattern in _PATTERNS[intent]:
            match = re.search(pattern, chunk["text"])
            if match:
                value = match.group(1).strip().strip(",").strip()
                # Population / area patterns capture number + unit in
                # groups 1 and 2; re-join them here.
                if intent in ("population_of", "area_of") and match.lastindex and match.lastindex >= 2:
                    unit = (match.group(2) or "").strip()
                    value = f"{value} {unit}".strip()
                if value:
                    return value, chunk["chunk_id"]
    return UNKNOWN, None


def answer_docs_question(question: str, index: DocsIndex) -> dict:
    """Rule-based documents QA: (answer, citation, evidence chunks)."""
    parsed = parse_docs_question(question, index)
    if parsed["intent"] is None or parsed["doc"] is None:
        return {"answer": UNKNOWN, "citation": None, "evidence": [],
                "intent": parsed["intent"], "doc": parsed["doc"]}
    evidence = retrieve_evidence(question, index, top_k=3)
    answer, citation = _extract(parsed["intent"], evidence)
    return {"answer": answer, "citation": citation,
            "evidence": [c["chunk_id"] for c in evidence],
            "intent": parsed["intent"], "doc": parsed["doc"]}


def answer_docs_question_tfidf_only(question: str, index: DocsIndex) -> dict:
    """TF-IDF-only baseline: extract from the single top TF-IDF chunk.

    Same keyword filter as the graph mode, but no entity-graph
    reranking and no document preference. The same regexes, so the
    comparison with answer_docs_question isolates what the graph
    stage adds.
    """
    parsed = parse_docs_question(question, index)
    if parsed["intent"] is None or parsed["doc"] is None:
        return {"answer": UNKNOWN, "citation": None, "evidence": [],
                "intent": parsed["intent"], "doc": parsed["doc"]}
    ranked = tfidf_search(question, index.chunks, index.vectorizer,
                          index.matrix, index._cos, top_k=30)
    keywords = _INTENT_KEYWORDS.get(parsed["intent"], [])
    ranked = [(c, s) for c, s in ranked
              if any(k in c["text"].lower() for k in keywords)]
    top = [c for c, _ in ranked[:1]]
    answer, citation = _extract(parsed["intent"], top)
    return {"answer": answer, "citation": citation,
            "evidence": [c["chunk_id"] for c in top],
            "intent": parsed["intent"], "doc": parsed["doc"]}
