"""Documents-mode ingestion for GraphRAG Enterprise QA.

Loads plain-text documents (one file per document), splits them into
chunks, extracts entities with rules (capitalised names, dates), and
builds an in-memory NetworkX graph:

  Document --CONTAINS--> Chunk --MENTIONS--> Entity

Retrieval is two-stage: a fast TF-IDF search over chunks finds the
relevant neighbourhood first, then the entity graph is traversed
around it (docs_qa.py). This mirrors the CSV mode's design
(rule-based first, extractive answers, evidence lines) but the
answers come from document text, not table aggregation.

Honest limits (see docs_mode.md): in-memory NetworkX only; rule-based
entity extraction misses paraphrases and coreference; chunk text is
the unit of retrieval, so an answer split across two chunks is missed.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter

import networkx as nx

# Chunking: sentences packed into ~900-char chunks with ~120-char overlap.
MAX_CHUNK_CHARS = 900
OVERLAP_CHARS = 120

# Words that are capitalised for grammar, not because they are entities.
_CAPITAL_STOPWORDS = {
    "the", "a", "an", "in", "on", "at", "to", "of", "for", "and", "or",
    "but", "with", "from", "by", "as", "it", "its", "is", "are", "was",
    "were", "this", "that", "these", "those", "he", "she", "they", "we",
    "i", "you", "his", "her", "their", "our", "your", "not", "no", "yes",
    "if", "when", "while", "after", "before", "during", "between",
    "through", "into", "over", "under", "about", "against", "within",
    "without", "upon", "per", "via", "also", "however", "therefore",
    "thus", "hence", "meanwhile", "furthermore", "moreover", "although",
    "though", "despite", "according", "following", "including",
    "located", "based", "known", "called", "one", "two", "three",
    "first", "second", "third", "new", "old", "great", "large", "small",
    "many", "much", "more", "most", "other", "another", "each", "every",
    "all", "both", "some", "any", "such", "only", "own", "same",
}

_YEAR_RE = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
# Runs of capitalised words (Unicode-aware), 1-3 words long.
_NAME_RE = re.compile(
    r"\b([A-ZÀ-ÖØ-Þ][\wÀ-ÿ'’\-]+(?:\s+[A-ZÀ-ÖØ-Þ][\wÀ-ÿ'’\-]+){0,2})\b"
)


def load_documents(data_dir: str) -> list[dict]:
    """Read *.txt files: first line is the title, the rest is the text."""
    docs = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".txt"):
            continue
        path = os.path.join(data_dir, fname)
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        title, _, text = raw.partition("\n")
        docs.append({"title": title.strip(), "text": text.strip(), "file": fname})
    return docs


def _sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation, keeping the punctuation."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9\"'“\(\[])",
                     text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, doc_title: str) -> list[dict]:
    """Pack sentences into ~MAX_CHUNK_CHARS chunks with overlap.

    Chunk ids are stable: "<Doc Title>#<index>". The overlap carries
    the last sentence(s) of the previous chunk forward so an answer
    near a boundary is not lost.
    """
    chunks: list[dict] = []
    current: list[str] = []
    current_len = 0
    index = 0

    def flush() -> None:
        nonlocal index
        if not current:
            return
        chunks.append({
            "chunk_id": f"{doc_title}#{index}",
            "doc": doc_title,
            "index": index,
            "text": " ".join(current),
        })
        index += 1

    for sent in _sentences(text):
        if current_len + len(sent) + 1 > MAX_CHUNK_CHARS and current:
            flush()
            # Overlap: carry the tail of the previous chunk forward.
            tail: list[str] = []
            tail_len = 0
            for s in reversed(current):
                if tail_len + len(s) > OVERLAP_CHARS and tail:
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            current = tail
            current_len = tail_len
        current.append(sent)
        current_len += len(sent) + 1
    flush()
    return chunks


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Rule-based entity extraction: capitalised names and years.

    Returns (name, kind) with kind in {"NAME", "DATE"}. Names are
    filtered against a stopword list and must contain at least one
    word longer than two letters. This is deliberately simple: it
    finds proper names reliably and misses paraphrases, which is
    stated as a limit in docs_mode.md.
    """
    found: list[tuple[str, str]] = []
    for year in sorted(set(_YEAR_RE.findall(text))):
        found.append((year, "DATE"))
    for match in _NAME_RE.finditer(text):
        name = re.sub(r"\s+", " ", match.group(1)).strip(" '’")
        words = name.split(" ")
        if not words or any(len(w) == 0 for w in words):
            continue
        if all(w.lower() in _CAPITAL_STOPWORDS for w in words):
            continue
        if len(name) < 3:
            continue
        found.append((name, "NAME"))
    return found


def build_docs_graph(documents: list[dict]) -> tuple[nx.MultiDiGraph, list[dict]]:
    """Build the Document/Chunk/Entity graph from loaded documents."""
    g = nx.MultiDiGraph()
    all_chunks: list[dict] = []
    for doc in documents:
        doc_node = ("Document", doc["title"])
        g.add_node(doc_node, type="Document", name=doc["title"])
        chunks = chunk_text(doc["text"], doc["title"])
        for chunk in chunks:
            chunk_node = ("Chunk", chunk["chunk_id"])
            g.add_node(chunk_node, type="Chunk", name=chunk["chunk_id"],
                       text=chunk["text"], doc=doc["title"])
            g.add_edge(doc_node, chunk_node, relation="CONTAINS")
            counts = Counter(name for name, _ in extract_entities(chunk["text"]))
            for name, count in counts.items():
                ent_node = ("Entity", name)
                if ent_node not in g:
                    g.add_node(ent_node, type="Entity", name=name)
                g.add_edge(chunk_node, ent_node, relation="MENTIONS", count=count)
            all_chunks.append(chunk)
    return g, all_chunks


def graph_stats(g: nx.MultiDiGraph) -> dict:
    """Node/edge counts by type (same shape as the CSV graph_stats)."""
    nodes: Counter = Counter()
    edges: Counter = Counter()
    for _, data in g.nodes(data=True):
        nodes[data.get("type", "?")] += 1
    for _, _, data in g.edges(data=True):
        edges[data.get("relation", "?")] += 1
    return {
        "total_nodes": g.number_of_nodes(),
        "total_edges": g.number_of_edges(),
        "nodes": dict(nodes),
        "edges": dict(edges),
    }


def build_tfidf(chunks: list[dict]):
    """TF-IDF over chunk texts (stage 1 of retrieval)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                                 sublinear_tf=True, stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return vectorizer, matrix, cosine_similarity


def tfidf_search(query: str, chunks: list[dict], vectorizer, matrix,
                 cosine_similarity, top_k: int = 5) -> list[tuple[dict, float]]:
    """Rank chunks by cosine similarity to the question (stage 1)."""
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, matrix)[0]
    order = sorted(range(len(chunks)), key=lambda i: -sims[i])[:top_k]
    return [(chunks[i], float(sims[i])) for i in order if sims[i] > 0]
