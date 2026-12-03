"""Papers-mode ingestion for GraphRAG Enterprise QA.

Loads arXiv papers (one .txt per paper, sectioned text from ar5iv),
splits them into section-aware chunks, extracts entities with rules,
and builds an in-memory NetworkX graph:

  Paper --CONTAINS--> Chunk --MENTIONS--> Entity / Method / Dataset / Metric
  Paper --CITES--> Paper            (reference titles matched to corpus titles)
  Paper --USES_METHOD--> Method     (named method of the paper, from its title)
  Paper --EVALUATES_ON--> Dataset  (benchmarks named in Experiments/Results)
  Paper --REPORTS--> Result        (metric + value on a dataset, where extractable)

Entity extraction is rule-based and gazetteer-driven (see below). The
method of each paper is taken from its own title (verified against
the manifest); datasets and metrics come from curated lists of the
benchmarks and scores this literature actually uses. Citation
matching is by exact normalized title, arXiv ID, or high token-set
overlap against the reference list.

Honest limits (see docs_papers.md): in-memory NetworkX only;
rule-based extraction bounds the graph (a method, dataset, or result
the rules miss is invisible); citation matching is title-based and
misses paraphrased or abbreviated references; result values are
extracted from prose near a dataset + metric mention and are only
trusted where verified by hand for the eval questions.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter

import networkx as nx

# Chunking: sentences packed into ~900-char chunks with ~120-char overlap.
MAX_CHUNK_CHARS = 900
OVERLAP_CHARS = 120

# ---------------------------------------------------------------------------
# Gazetteers
# ---------------------------------------------------------------------------

# Method introduced by each paper, keyed by arXiv ID. Taken from the
# paper's own title (verified against data_papers/corpus_papers.json).
# Papers without a named method (surveys, benchmarks, eval studies)
# map to an empty list. Aliases are alternate names the literature
# uses for the same method.
METHODS: dict[str, list[str]] = {
    "2005.11401": ["RAG"],
    "2004.04906": ["DPR"],
    "2007.01282": ["FiD"],
    "2002.08909": ["REALM"],
    "2212.10496": ["HyDE"],
    "2208.03299": ["ATLAS"],
    "2310.11511": ["Self-RAG"],
    "2308.09687": ["Graph of Thoughts", "GoT"],
    "2308.09729": ["MindMap"],
    "2307.07697": ["Think-on-Graph", "ToG"],
    "2305.09645": ["StructGPT"],
    "2312.06185": ["KnowGPT"],
    "2306.04136": ["KAPING"],
    "2310.01061": ["RoG"],
    "2305.06983": ["FLARE"],
    "2309.15217": ["Ragas"],
    "2311.09476": ["ARES"],
    "2312.07559": ["PaperQA"],
    "2310.20158": ["GAR"],
    "2305.02437": ["Self-Memory", "SelfMem"],
    "2311.04177": ["ARM-RAG"],
    "2309.11206": ["Retrieve-Rewrite-Answer", "RRA"],
    "2310.15484": ["NuTrea"],
    "2401.15884": ["CRAG"],
    "2404.16130": ["GraphRAG"],
    "2410.05779": ["LightRAG"],
    "2405.14831": ["HippoRAG"],
    "2401.18059": ["RAPTOR"],
    "2402.07630": ["G-Retriever"],
    "2409.05591": ["MemoRAG"],
    "2409.13731": ["KAG"],
    "2407.10805": ["Think-on-Graph 2.0", "ToG 2.0"],
    "2408.04948": ["HybridRAG"],
    "2411.05844": ["LEGO-GraphRAG"],
    "2406.11460": ["TRACE"],
    "2407.12216": ["Mindful-RAG"],
    "2410.22353": ["RuleRAG"],
    "2412.05547": ["KG-Retriever"],
    "2412.18431": ["GeAR"],
    "2412.18644": ["DynaGRAG"],
    "2412.17032": ["MINTQA"],
    "2412.15272": ["SimGRAG"],
    "2509.21710": ["Think-on-Graph 3.0", "ToG 3.0"],
    "2506.02404": ["GraphRAG-Bench"],
    "2501.14300": ["Fast Think-on-Graph", "Fast ToG"],
    "2502.01113": ["GFM-RAG"],
    "2503.06474": ["ROGRAG"],
}

# Benchmark datasets this literature evaluates on. Short names match
# on word boundaries only (so "NQ" does not match "inquiry").
DATASETS = [
    "HotpotQA", "Natural Questions", "TriviaQA", "2WikiMultihopQA",
    "MuSiQue", "PopQA", "WebQuestions", "SQuAD", "MS MARCO", "FEVER",
    "ComplexWebQuestions", "GrailQA", "WebQSP", "MetaQA", "LC-QuAD",
    "QALD", "MINTQA", "WikiQA", "StrategyQA", "ASQA", "ELI5",
    "Wizard of Wikipedia", "KILT", "CWQ", "NQ", "TQA",
    "Simple Questions", "WebQuestionsSP", "FreebaseQA",
    "PubHealth", "Biography", "ARC-Challenge",
    "ExplaGraphs", "SceneGraphs", "2WikiMQA",
]

METRICS = [
    "exact match", "EM", "F1", "accuracy", "Accuracy", "BLEU", "ROUGE",
    "ROUGE-L", "recall", "Recall", "precision", "Precision", "MRR",
    "nDCG", "Hits@1", "Hits@10", "Hit@1", "Hit@5", "F1 score",
    "faithfulness", "answer relevancy", "context precision",
    "context recall",
]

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
_NAME_RE = re.compile(
    r"\b([A-ZÀ-ÖØ-Þ][\wÀ-ÿ'’\-]+(?:\s+[A-ZÀ-ÖØ-Þ][\wÀ-ÿ'’\-]+){0,2})\b"
)
_ARXIV_ID_RE = re.compile(r"arxiv:(\d{4}\.\d{4,5})", re.I)

# Sections that hold a paper's own experimental evidence (datasets +
# results). Abstracts and Conclusions restate the paper's own
# results; Introductions and Related Work are excluded because they
# report other papers' numbers.
_RESULT_SECTIONS = ("abstract", "experiment", "result", "evaluation",
                    "benchmark", "ablation", "comparison", "analysis",
                    "conclusion")


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def _word_boundary_match(needle: str, text: str) -> bool:
    return re.search(r"\b" + re.escape(needle) + r"\b", text,
                     flags=re.I) is not None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_papers(data_dir: str) -> list[dict]:
    """Read data_papers/*.txt: header lines + '## Section' blocks.

    Returns dicts with id, title, authors, year, license, sections
    (list of (heading, text)), references (list of raw lines), text.
    """
    papers = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".txt"):
            continue
        pid = fname[:-4]
        with open(os.path.join(data_dir, fname), encoding="utf-8") as f:
            raw = f.read()
        lines = raw.split("\n")
        header = {}
        body_start = 0
        for i, line in enumerate(lines):
            m = re.match(r"^(arXiv|Authors|Year|License):\s*(.*)$", line)
            if m:
                header[m.group(1).lower()] = m.group(2).strip()
            elif line.startswith("## "):
                body_start = i
                break
        title = lines[0].strip()
        sections: list[tuple[str, str]] = []
        references: list[str] = []
        current_heading: str | None = None
        current_parts: list[str] = []

        def flush():
            nonlocal current_parts
            if current_heading is not None and current_parts:
                sections.append((current_heading,
                                 " ".join(current_parts)))
            current_parts = []

        for line in lines[body_start:]:
            if line.startswith("## References"):
                flush()
                current_heading = "References"
                current_parts = []
                continue
            if line.startswith("## "):
                flush()
                current_heading = line[3:].strip()
                current_parts = []
                continue
            if current_heading == "References":
                m = re.match(r"^\[\d+\]\s*(.*)$", line.strip())
                if m and m.group(1):
                    references.append(m.group(1))
                elif references and line.strip():
                    # Bibliography entries wrap across lines in ar5iv.
                    references[-1] += " " + line.strip()
            elif line.strip():
                current_parts.append(line.strip())
        flush()
        # The reference list is also a chunked section: without it,
        # no chunk ever contains a cited paper's title, so a citation
        # for "which paper cites X" has nowhere to point. Appended
        # last, so earlier chunk ids are unchanged.
        if references:
            sections.append(("References", " ".join(references)))
        text = "\n\n".join(f"## {h}\n{t}" for h, t in sections)
        papers.append({
            "id": pid, "title": title,
            "authors": header.get("authors", ""),
            "year": header.get("year", ""),
            "license": header.get("license", ""),
            "sections": sections, "references": references,
            "text": text, "file": fname,
        })
    return papers


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9\"'“\(\[])",
                     text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


def chunk_paper(paper: dict) -> list[dict]:
    """Section-aware chunking: sentences packed into ~900-char chunks
    with ~120-char overlap, never crossing a section boundary.

    Chunk ids are stable: "<arXiv ID>#<index>". The section is kept
    on the chunk so retrieval can prefer Experiments/Results.
    """
    chunks: list[dict] = []
    index = 0
    for heading, text in paper["sections"]:
        current: list[str] = []
        current_len = 0

        def flush():
            nonlocal index
            if not current:
                return
            chunks.append({
                "chunk_id": f"{paper['id']}#{index}",
                "doc": paper["id"],
                "title": paper["title"],
                "section": heading,
                "index": index,
                "text": " ".join(current),
            })
            index += 1

        for sent in _sentences(text):
            if current_len + len(sent) + 1 > MAX_CHUNK_CHARS and current:
                flush()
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


# ---------------------------------------------------------------------------
# Entities and citation matching
# ---------------------------------------------------------------------------

def _method_mentions(text: str) -> set[str]:
    """Named methods mentioned in the text (gazetteer + acronym scan)."""
    found: set[str] = set()
    for names in METHODS.values():
        for name in names:
            if _word_boundary_match(name, text):
                found.add(names[0])  # canonical: first alias
    # Acronym scan: 2-6 letter all-caps tokens that are known methods.
    known_acronyms = {n for names in METHODS.values() for n in names
                      if re.fullmatch(r"[A-Z][A-Z0-9\-]{1,5}", n)}
    for tok in set(re.findall(r"\b[A-Z][A-Z0-9\-]{1,5}\b", text)):
        if tok in known_acronyms:
            found.add(tok)
    return found


# Canonical dataset names: short forms and aliases map to one name, so
# "NQ" and "Natural Questions" do not count as two datasets.
_DATASET_CANON = {
    "NQ": "Natural Questions",
    "TQA": "TriviaQA",
    "CWQ": "ComplexWebQuestions",
    "2Wiki": "2WikiMultihopQA",
    "2WikiMQA": "2WikiMultihopQA",
    "WebQuestionsSP": "WebQSP",
}


def _dataset_mentions(text: str) -> set[str]:
    return {_DATASET_CANON.get(d, d)
            for d in DATASETS if _word_boundary_match(d, text)}


def _metric_mentions(text: str) -> set[str]:
    found = set()
    for m in METRICS:
        if _word_boundary_match(m, text):
            found.add(m)
    return found


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Rule-based entities: methods, datasets, metrics, names, years."""
    found: list[tuple[str, str]] = []
    for name in sorted(_method_mentions(text)):
        found.append((name, "METHOD"))
    for name in sorted(_dataset_mentions(text)):
        found.append((name, "DATASET"))
    for name in sorted(_metric_mentions(text)):
        found.append((name, "METRIC"))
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


def match_citations(paper: dict, papers_by_id: dict[str, dict]) -> set[str]:
    """Papers in the corpus that this paper's references cite.

    Three signals, strongest first: an arXiv ID in the reference
    line, the corpus title as a substring of the reference line, or
    a token-set overlap of 0.8+ between title and reference line.
    """
    cited: set[str] = set()
    titles = {pid: _normalize(p["title"]) for pid, p in papers_by_id.items()}
    title_words = {pid: set(t.split()) - {"a", "an", "the", "of", "for",
                                           "on", "in", "and", "with",
                                           "to", "from", "via", "using"}
                   for pid, t in titles.items()}
    for ref in paper["references"]:
        m = _ARXIV_ID_RE.search(ref)
        if m and m.group(1) in papers_by_id:
            cited.add(m.group(1))
            continue
        ref_norm = _normalize(ref)
        ref_words = set(ref_norm.split())
        for pid, title_norm in titles.items():
            if pid == paper["id"]:
                continue
            if title_norm and title_norm in ref_norm:
                cited.add(pid)
                continue
            words = title_words[pid]
            if len(words) >= 4:
                overlap = len(words & ref_words) / len(words)
                if overlap >= 0.8:
                    cited.add(pid)
    return cited


def _is_result_section(heading: str) -> bool:
    h = heading.lower()
    return any(k in h for k in _RESULT_SECTIONS)


# ---------------------------------------------------------------------------
# Result extraction
# ---------------------------------------------------------------------------

# Table-column abbreviations mapped to the dataset they stand for.
_TABLE_DATASET_ALIASES = {
    "TQA": "TriviaQA",
    "Pub": "PubHealth",
    "Bio": "Biography",
    "ARC": "ARC-Challenge",
    "2Wiki": "2WikiMultihopQA",
    "2WikiMQA": "2WikiMultihopQA",
    "NQ": "Natural Questions",
    "Average": "Average",
}

# Table metric labels mapped to canonical metric names.
_TABLE_METRIC_ALIASES = {
    "(accuracy)": "accuracy", "(acc)": "accuracy",
    "(factscore)": "FactScore", "(fs)": "FactScore",
    "(em)": "EM", "(rg)": "ROUGE", "(mau)": "MAUVE",
    "(pre)": "precision", "(rec)": "recall",
    "(f1)": "F1", "(bleu)": "BLEU", "(rouge)": "ROUGE",
    "(rouge-l)": "ROUGE-L",
}

_KNOWN_METHOD_NAMES = {n for names in METHODS.values() for n in names}


def _norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _collapse_dup_number(cell: str) -> str:
    """ar5iv renders LaTeX math with the number duplicated ('32.3 32.3')."""
    m = re.fullmatch(r"(\d[\d,]*(?:\.\d+)?)\s+\1", cell.strip())
    return m.group(1) if m else cell.strip()


def _clean_cell(cell: str) -> str:
    """Strip LaTeX markup from a table cell ('43.9 \\underline{43.9}'
    -> '43.9 43.9', '\\mathbf{67.9}' -> '67.9')."""
    cell = re.sub(r"\\(?:mathbf|underline|bar|overline|textit|textsc)\{([^}]*)\}", r"\1", cell)
    cell = cell.replace("¯", " ").replace("$", " ")
    cell = re.sub(r"[{}]", " ", cell)
    return " ".join(cell.split())


def _parse_number_cell(cell: str) -> float | None:
    cell = _collapse_dup_number(_clean_cell(cell)).replace(",", "")
    if cell in ("-", "–", "—", ""):
        return None
    try:
        value = float(cell)
    except ValueError:
        return None
    return value if 0 <= value <= 1000 else None


def _parse_table_segment(seg: str) -> list[dict]:
    """Parse one flattened [TABLE] segment into (method, dataset,
    metric, value) triples.

    The header must map datasets to metrics either one-to-one
    (e.g. PopQA | Bio | Pub | ARC, then (Accuracy) | (FactScore) |
    (Accuracy) | (Accuracy)) or uniformly (each dataset takes the
    same number of consecutive metric columns, e.g. MuSiQue | 2Wiki
    | HotpotQA | Average, then R@2 | R@5 | R@2 | R@5 | ...).
    Headers where one dataset spans a different number of metric
    columns than the others cannot be recovered from the flattened
    text and are skipped.
    """
    cells = [c.strip() for c in seg.split("|")]
    cells = [c for c in cells if c]
    if len(cells) < 6:
        return []
    # Header: leading cells that are datasets, the literal "Method",
    # or metric labels. Stop at the first other cell.
    datasets: list[str] = []
    metrics: list[str] = []
    i = 0
    while i < len(cells):
        c = cells[i]
        low = c.lower()
        if c in DATASETS or c in _TABLE_DATASET_ALIASES:
            datasets.append(_TABLE_DATASET_ALIASES.get(c, c))
            i += 1
        elif low in _TABLE_METRIC_ALIASES:
            metrics.append(_TABLE_METRIC_ALIASES[low])
            i += 1
        elif low in ("method", "r@2", "r@5", "r@10"):
            if low.startswith("r@"):
                metrics.append(c)
            i += 1
        else:
            break
    if not datasets or not metrics:
        return []
    if len(metrics) % len(datasets) != 0:
        return []
    per = len(metrics) // len(datasets)
    col_map: list[tuple[str, str]] = []
    for di, d in enumerate(datasets):
        for mi in range(per):
            col_map.append((d, metrics[di * per + mi]))
    k = len(col_map)
    # Rows: a label followed by k value cells (numbers or '-').
    # A label whose next cell is a name (not a number or '-') is a
    # sub-header ("LLaMA2-hf-7b", "Baselines with retrieval"): skip
    # one cell. A data row records only its non-missing values, at
    # their correct columns, and advances past the whole row. The
    # last sub-header seen is kept as the row's group, because a
    # method can appear under two base models with different values
    # (e.g. CRAG 54.9 vs 59.8 on PopQA in the CRAG paper's table).
    triples: list[dict] = []
    group = ""
    j = i
    while j < len(cells):
        label = cells[j]
        if _parse_number_cell(label) is not None:
            j += 1
            continue
        if re.fullmatch(r"[\-\u2013\u2014\s]*", label):
            j += 1
            continue
        row_cells = cells[j + 1:j + 1 + k]
        if len(row_cells) < k:
            break
        first = row_cells[0]
        if _parse_number_cell(first) is None and first not in ("-", "–", "—"):
            group = label
            j += 1
            continue
        values = [_parse_number_cell(c) for c in row_cells]
        for (d, metric), value in zip(col_map, values):
            if value is None:
                continue
            triples.append({"method": label, "group": group,
                            "dataset": d, "metric": metric,
                            "value": value})
        j += 1 + k
    return triples


_MARGIN_RE = re.compile(
    r"outperform\w*\s+([A-Z][\w\-\. ]{1,30}?)\s+by\s+(?:margins? of\s+)?"
    r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+"
    r"(accuracy|FactScore|F1|exact match|EM|ROUGE|BLEU|recall|precision)?"
    r"(?:\s+on\s+([A-Z][\w\- ]+?))?(?:[,\.]|$)", re.I)


def extract_results(paper: dict, chunks: list[dict]) -> list[dict]:
    """(method, dataset, metric, value) results for one paper.

    Two sources, both checkable against the chunk they came from:
    * "absolute": rows of a results table whose header maps datasets
      to metrics one-to-one (see _parse_table_segment).
    * "margin": a prose sentence "<method A> outperformed <method B>
      by N% <metric> on <dataset>" where B is a known method.
    A triple is recorded once per (kind, method, dataset, metric).
    """
    results: list[dict] = []
    seen: set[tuple] = set()
    # Candidate method names for the margin subject: the paper's own
    # method plus every method label in its results tables. A paper
    # can report margins for a variant (Self-CRAG) that is not the
    # paper's headline method, and the table labels are the only
    # place the variant name appears as a method.
    paper_methods: set[str] = set(METHODS.get(paper["id"], []))
    for chunk in chunks:
        if chunk["doc"] != paper["id"]:
            continue
        for seg in re.findall(r"\[TABLE\] ([^\[]*)", chunk["text"]):
            for t in _parse_table_segment(seg):
                paper_methods.add(t["method"])
    for chunk in chunks:
        if chunk["doc"] != paper["id"]:
            continue
        if not _is_result_section(chunk["section"]):
            continue
        for seg in re.findall(r"\[TABLE\] ([^\[]*)", chunk["text"]):
            for t in _parse_table_segment(seg):
                key = ("absolute", t["method"], t.get("group", ""),
                       t["dataset"], t["metric"])
                if key in seen:
                    continue
                seen.add(key)
                results.append({"kind": "absolute", **t,
                                "chunk_id": chunk["chunk_id"]})
        for sent in _sentences(chunk["text"]):
            for m in _MARGIN_RE.finditer(sent):
                baseline = m.group(1).strip()
                if not any(_norm_label(baseline) == _norm_label(known)
                           for known in _KNOWN_METHOD_NAMES):
                    # Pronoun baseline ("outperformed it by ..."): the
                    # compared-against method is named earlier in the
                    # sentence ("Compared with ... Self-RAG, ...").
                    before = sent[:m.start()]
                    cands = [n for n in _KNOWN_METHOD_NAMES
                             if _word_boundary_match(n, before)]
                    if not cands:
                        continue
                    baseline = sorted(cands, key=len)[-1]
                dataset = (m.group(4) or "").strip()
                if not dataset or dataset not in DATASETS:
                    continue
                metric = (m.group(3) or "accuracy").strip()
                # The margin's subject is the method named just before
                # the verb ("Self-CRAG outperformed it ..."), not
                # always the paper's headline method. Take the
                # candidate whose match ends closest to the verb;
                # longest name wins a tie (so "Self-CRAG" beats
                # "CRAG" inside it).
                before_verb = sent[:m.start()]
                subject = METHODS.get(paper["id"], [paper["id"]])[0]
                best_end = -1
                for name in paper_methods:
                    for mm in re.finditer(
                            r"(?<![A-Za-z0-9])" + re.escape(name) +
                            r"(?![A-Za-z0-9])", before_verb):
                        if (mm.end() > best_end
                                or (mm.end() == best_end
                                    and len(name) > len(subject))):
                            best_end = mm.end()
                            subject = name
                key = ("margin", subject, baseline, dataset, metric)
                if key in seen:
                    continue
                seen.add(key)
                results.append({
                    "kind": "margin",
                    "method": subject,
                    "baseline": baseline, "dataset": dataset,
                    "metric": metric, "value": float(m.group(2)),
                    "chunk_id": chunk["chunk_id"],
                    "sentence": sent[:400],
                })
    return results


# ---------------------------------------------------------------------------
# Graph build
# ---------------------------------------------------------------------------

def build_papers_graph(papers: list[dict]):
    """Build the Paper/Chunk/Method/Dataset/Metric/Entity graph.

    Returns (graph, chunks, facts) where facts[paper_id] holds the
    computed per-paper sets: methods, datasets, cites, cited_by,
    and the extracted results list.
    """
    g = nx.MultiDiGraph()
    papers_by_id = {p["id"]: p for p in papers}
    all_chunks: list[dict] = []
    facts: dict[str, dict] = {}

    for paper in papers:
        pid = paper["id"]
        paper_node = ("Paper", pid)
        g.add_node(paper_node, type="Paper", name=pid,
                   title=paper["title"], year=paper["year"])
        chunks = chunk_paper(paper)
        methods: set[str] = set()
        datasets: set[str] = set()
        for chunk in chunks:
            chunk_node = ("Chunk", chunk["chunk_id"])
            g.add_node(chunk_node, type="Chunk", name=chunk["chunk_id"],
                       text=chunk["text"], doc=pid,
                       section=chunk["section"])
            g.add_edge(paper_node, chunk_node, relation="CONTAINS")
            for name, kind in extract_entities(chunk["text"]):
                node = (kind, name)
                if node not in g:
                    g.add_node(node, type=kind, name=name)
                g.add_edge(chunk_node, node, relation="MENTIONS")
                if kind == "METHOD":
                    methods.add(name)
                elif kind == "DATASET":
                    # "Evaluated on" means named in the paper's own
                    # results sections (abstract, experiments,
                    # results, evaluation, conclusion). A dataset
                    # named only in the references (e.g. HotpotQA
                    # cited by the GraphRAG paper) is not an
                    # evaluation dataset.
                    if _is_result_section(chunk["section"]):
                        datasets.add(name)
            all_chunks.append(chunk)
        # The paper's own method (from its title) counts even if the
        # body text never spells it out.
        for name in METHODS.get(pid, []):
            methods.add(name)
            node = ("Method", name)
            if node not in g:
                g.add_node(node, type="Method", name=name)
            g.add_edge(paper_node, node, relation="USES_METHOD")
        cites = match_citations(paper, papers_by_id)
        for cited_id in sorted(cites):
            g.add_edge(paper_node, ("Paper", cited_id), relation="CITES")
        results = extract_results(paper, chunks)
        for r in results:
            tag = r["kind"]
            if tag == "margin":
                node_name = (f"{pid}#margin-over-{r['baseline']}"
                             f"#{r['dataset']}#{r['metric']}")
            else:
                node_name = (f"{pid}#{r['method']}"
                             f"#{r.get('group', '')}"
                             f"#{r['dataset']}#{r['metric']}")
            node = ("Result", node_name)
            g.add_node(node, type="Result", name=node_name,
                       kind=tag, value=r["value"], dataset=r["dataset"],
                       metric=r["metric"], method=r["method"])
            g.add_edge(paper_node, node, relation="REPORTS")
            g.add_edge(node, ("Dataset", r["dataset"]),
                       relation="ON_DATASET")
            g.add_edge(node, ("Metric", r["metric"]),
                       relation="HAS_METRIC")
        facts[pid] = {"methods": methods, "datasets": datasets,
                      "cites": cites, "cited_by": set(),
                      "results": results,
                      "methods_own": METHODS.get(pid, [])}
    for pid, f in facts.items():
        for cited_id in f["cites"]:
            if cited_id in facts:
                facts[cited_id]["cited_by"].add(pid)
    return g, all_chunks, facts


def graph_stats(g: nx.MultiDiGraph) -> dict:
    """Node/edge counts by type (same shape as the docs graph_stats)."""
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
