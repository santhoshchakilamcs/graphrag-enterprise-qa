"""Fetch the papers-mode corpus: AI research papers on RAG / GraphRAG / KG-QA.

One command reproduces the corpus:

    python fetch_corpus_papers.py

Steps per paper:
  1. Metadata from the arXiv API (title, authors, year, categories).
  2. License from the arXiv abstract page (the API does not expose it).
  3. Full text from ar5iv HTML (sectioned text, references kept as a
     numbered list). Fallback: PDF via PyMuPDF when ar5iv fails.
  4. Verification: non-empty text, an abstract, and at least an
     Introduction plus a Method/Experiments/Results section. Papers
     that fail are dropped and recorded in the manifest.

Output: data_papers/<arXiv ID>.txt + data_papers/corpus_papers.json.

Corpus design (see docs_papers.md): ~60 papers on retrieval-augmented
generation, knowledge-graph QA, and GraphRAG. Six 2020-2022 foundations
(RAG, DPR, FiD, REALM, HyDE, ATLAS) are included deliberately so
method-lineage questions have their cited foundations in-corpus; the
rest are 2023-2025. Only papers whose licence permits redistribution
with attribution are kept (arXiv non-exclusive licence, CC variants).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

# arXiv IDs in selection order: foundations, then 2023, 2024, 2025.
PAPER_IDS = [
    # Foundations (2020-2022) - lineage roots, flagged in the manifest.
    "2005.11401", "2004.04906", "2007.01282", "2002.08909",
    "2212.10496", "2208.03299",
    # 2023
    "2310.11511", "2308.09687", "2308.09729", "2307.07697",
    "2305.09645", "2312.06185", "2312.10997", "2306.04136",
    "2310.01061", "2308.11730", "2305.06983", "2306.04009",
    "2309.01431", "2309.15217", "2311.09476", "2312.07559",
    "2311.08377", "2306.08302", "2310.20158", "2312.08976",
    "2305.02437", "2311.04177", "2309.11206", "2310.15484",
    # 2024
    "2401.15884", "2404.16130", "2410.05779", "2405.14831",
    "2401.18059", "2402.07630", "2409.05591", "2409.13731",
    "2407.10805", "2408.08921", "2408.04948", "2411.05844",
    "2406.11460", "2407.12216", "2410.22353", "2412.05547",
    "2412.18431", "2412.18644", "2501.00309", "2412.17031",
    "2412.17032", "2412.15272",
    # 2025
    "2509.21710", "2506.02404", "2501.13958", "2501.14300",
    "2502.11371", "2502.01113", "2503.06474", "2501.15378",
]

FOUNDATIONS = set(PAPER_IDS[:6])

UA = {"User-Agent": "graphrag-enterprise-qa/1.0 (research project; "
                    "mailto:santhoshchakilamsch@gmail.com)"}
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "data_papers")

NS = {"a": "http://www.w3.org/2005/Atom"}


def http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_metadata(ids: list[str]) -> dict[str, dict]:
    """Title/authors/year/categories from the arXiv API (id_list)."""
    meta: dict[str, dict] = {}
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        url = ("https://export.arxiv.org/api/query?id_list=" + ",".join(chunk)
               + "&max_results=100")
        root = ET.fromstring(http_get(url))
        for e in root.findall("a:entry", NS):
            pid = e.find("a:id", NS).text.rsplit("/", 1)[-1].split("v")[0]
            meta[pid] = {
                "title": " ".join(e.find("a:title", NS).text.split()),
                "authors": [a.find("a:name", NS).text
                            for a in e.findall("a:author", NS)],
                "year": e.find("a:published", NS).text[:4],
                "categories": [c.get("term")
                               for c in e.findall("a:category", NS)],
            }
        time.sleep(3.5)  # arXiv asks for at most one request per 3s.
    return meta


def fetch_license(pid: str) -> str:
    """Licence from the arXiv abstract page (the API does not expose it)."""
    try:
        html = http_get(f"https://arxiv.org/abs/{pid}", timeout=30).decode(
            "utf-8", "replace")
    except Exception:
        return "unknown"
    m = re.search(r"creativecommons\.org/licenses/([a-z\-]+)/([0-9.]+)",
                  html)
    if m:
        return f"CC {m.group(1).upper()} {m.group(2)}"
    if "creativecommons.org/publicdomain/zero/1.0" in html:
        return "CC0 1.0"
    if "arxiv.org/licenses/nonexclusive-distrib" in html:
        return "arXiv non-exclusive-distrib 1.0"
    return "unknown"


def ar5iv_to_text(html: bytes) -> tuple[str, list[str], list[str]]:
    """ar5iv HTML -> (sectioned plain text, section headings, references).

    Sections are marked '## <Heading>' so ingestion can chunk per
    section. References are returned as a numbered list of raw texts.
    Walks top-level <section> elements (ar5iv/LaTeXML structure);
    the abstract lives in a <div class="ltx_abstract"> with no h2.
    """
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    article = soup.find("article")
    if article is None:
        return "", [], []

    sections: list[tuple[str, str]] = []
    references: list[str] = []

    def section_text(sec) -> str:
        parts: list[str] = []
        for p in sec.find_all("p"):
            t = p.get_text(" ", strip=True)
            if t:
                parts.append(t)
        for table in sec.find_all("table"):
            cells = [c.get_text(" ", strip=True)
                     for c in table.find_all(["td", "th"])]
            cells = [c for c in cells if c]
            if cells:
                parts.append("[TABLE] " + " | ".join(cells))
        for cap in sec.find_all("figcaption"):
            t = cap.get_text(" ", strip=True)
            if t:
                parts.append("[FIGURE] " + t)
        return " ".join(parts)

    # Abstract first (no h2 of its own in ar5iv output).
    abs_div = article.find("div", class_="ltx_abstract")
    if abs_div is not None:
        t = abs_div.get_text(" ", strip=True)
        t = re.sub(r"^Abstract\s*", "", t)
        if t:
            sections.append(("Abstract", t))

    for sec in article.find_all("section", recursive=True):
        classes = sec.get("class") or []
        if "ltx_bibliography" in classes:
            for li in sec.find_all("li"):
                t = li.get_text(" ", strip=True)
                if t:
                    references.append(t)
            continue
        if "ltx_section" not in classes and "ltx_appendix" not in classes:
            continue
        # Only top-level sections: skip subsections (handled via parent).
        if sec.find_parent("section") is not None:
            continue
        h = sec.find(["h1", "h2", "h3"])
        heading = h.get_text(" ", strip=True) if h else "Section"
        if heading.lower().startswith("references"):
            for li in sec.find_all("li"):
                t = li.get_text(" ", strip=True)
                if t:
                    references.append(t)
            continue
        t = section_text(sec)
        if t:
            sections.append((heading, t))

    headings = [h for h, _ in sections]
    body = "\n\n".join(f"## {h}\n{t}" for h, t in sections)
    return body, headings, references


def pdf_to_text(pdf_bytes: bytes) -> tuple[str, list[str], list[str]]:
    """PDF fallback via PyMuPDF: flat text, headings guessed from lines."""
    import pymupdf
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages = [p.get_text() for p in doc]
    raw = "\n".join(pages)
    # Split on likely section headings (numbered or all-caps lines).
    parts = re.split(r"\n(?=(?:\d+\.?\s+)?(Abstract|Introduction|Related Work|"
                     r"Method|Methodology|Approach|Experiments?|Results?|"
                     r"Evaluation|Discussion|Conclusion|Limitations|"
                     r"References|Bibliography)\b)",
                     raw, flags=re.I)
    sections: list[tuple[str, str]] = []
    refs: list[str] = []
    buf = ""
    heading = "Front matter"
    for part in parts:
        if re.match(r"^(?:\d+\.?\s+)?(Abstract|Introduction|Related Work|"
                    r"Method|Methodology|Approach|Experiments?|Results?|"
                    r"Evaluation|Discussion|Conclusion|Limitations|"
                    r"References|Bibliography)\b", part.strip(), re.I):
            if buf.strip():
                sections.append((heading, " ".join(buf.split())))
            heading = part.strip()
            buf = ""
            if heading.lower().startswith(("references", "bibliography")):
                refs = [l.strip() for l in raw.split("\n") if l.strip()]
        else:
            buf += " " + part
    if buf.strip():
        sections.append((heading, " ".join(buf.split())))
    headings = [h for h, _ in sections]
    body = "\n\n".join(f"## {h}\n{t}" for h, t in sections)
    return body, headings, refs


def verify(text: str, headings: list[str]) -> str | None:
    """Return a drop reason, or None if the paper is usable.

    Surveys and roadmaps legitimately have no Method section, so a
    paper with an abstract, an introduction, and at least six
    sections also passes.
    """
    if len(text) < 5000:
        return f"text too short ({len(text)} chars)"
    low = [h.lower() for h in headings]
    if not any("abstract" in h for h in low):
        return "no Abstract section"
    if not any("introduction" in h for h in low):
        return "no Introduction section"
    has_method = any(any(k in h for k in ("method", "approach", "experiment",
                                           "result", "evaluation"))
                     for h in low)
    if not has_method and len(headings) < 6:
        return "no Method/Experiments/Results section"
    return None


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"fetching metadata for {len(PAPER_IDS)} papers ...")
    meta = fetch_metadata(PAPER_IDS)
    print(f"metadata ok for {len(meta)} papers")
    missing = [p for p in PAPER_IDS if p not in meta]
    if missing:
        print("WARNING no metadata for:", missing)

    manifest = {"source": "arXiv (api + ar5iv HTML, PDF fallback)",
                "license_note": ("Only papers whose licence permits "
                                 "redistribution with attribution are "
                                 "kept: arXiv non-exclusive-distrib 1.0 "
                                 "and CC variants."),
                "retrieved": "2026-12-02",
                "documents": [], "dropped": []}
    for pid in PAPER_IDS:
        m = meta.get(pid)
        if not m:
            manifest["dropped"].append({"id": pid, "reason": "no metadata"})
            continue
        source = "ar5iv"
        try:
            html = http_get(f"https://ar5iv.labs.arxiv.org/html/{pid}")
            text, headings, refs = ar5iv_to_text(html)
        except Exception as e:
            print(f"  {pid}: ar5iv failed ({e}), trying PDF")
            source = "pdf"
            try:
                pdf = http_get(f"https://arxiv.org/pdf/{pid}")
                text, headings, refs = pdf_to_text(pdf)
            except Exception as e2:
                manifest["dropped"].append(
                    {"id": pid, "title": m["title"], "reason": f"fetch failed: {e2}"})
                print(f"  {pid}: DROPPED fetch failed")
                continue
        reason = verify(text, headings)
        if reason:
            manifest["dropped"].append(
                {"id": pid, "title": m["title"], "reason": reason})
            print(f"  {pid}: DROPPED {reason}")
            continue
        lic = fetch_license(pid)
        if lic == "unknown":
            manifest["dropped"].append(
                {"id": pid, "title": m["title"],
                 "reason": "licence could not be determined"})
            print(f"  {pid}: DROPPED licence unknown")
            continue
        body = (f"{m['title']}\n"
                f"arXiv: {pid}\n"
                f"Authors: {', '.join(m['authors'])}\n"
                f"Year: {m['year']}\n"
                f"License: {lic}\n\n{text}")
        if refs:
            body += "\n\n## References\n" + "\n".join(
                f"[{i + 1}] {r}" for i, r in enumerate(refs))
        fname = f"{pid}.txt"
        with open(os.path.join(OUT_DIR, fname), "w", encoding="utf-8") as f:
            f.write(body)
        manifest["documents"].append({
            "id": pid, "title": m["title"], "authors": m["authors"],
            "year": m["year"], "categories": m["categories"],
            "license": lic, "file": fname,
            "bytes": len(body.encode("utf-8")), "chars": len(body),
            "sections": headings, "source": source,
            "foundation": pid in FOUNDATIONS,
        })
        print(f"  {pid} {m['year']} {len(body)} chars, "
              f"{len(headings)} sections, {len(refs)} refs, {lic}, {source}")
        time.sleep(1.0)
    with open(os.path.join(OUT_DIR, "corpus_papers.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"kept {len(manifest['documents'])}, "
          f"dropped {len(manifest['dropped'])}")


if __name__ == "__main__":
    main()
