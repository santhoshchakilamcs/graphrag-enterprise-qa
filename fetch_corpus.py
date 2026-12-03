#!/usr/bin/env python3
"""Download the docs-mode corpus: plain-text extracts of 60 country
articles from Wikipedia (public, openly licensed under CC BY-SA).

Uses the MediaWiki API (action=query, prop=extracts, explaintext=1).
Each article is saved as data_docs/<Title>.txt with the title on the
first line. A manifest (data_docs/corpus.json) records the source,
the retrieval date, and per-document byte counts.

Run: python3 fetch_corpus.py
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://en.wikipedia.org/w/api.php"
UA = "graphrag-docs-mode/1.0 (research project; python urllib)"
MAX_RETRIES = 6
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_docs")

COUNTRIES = [
    # Europe (18)
    "France", "Germany", "Italy", "Spain", "United Kingdom", "Netherlands",
    "Belgium", "Switzerland", "Austria", "Poland", "Greece", "Portugal",
    "Sweden", "Norway", "Denmark", "Finland", "Ireland", "Ukraine",
    # Asia (20)
    "Japan", "China", "India", "Indonesia", "Pakistan", "Bangladesh",
    "Thailand", "Vietnam", "Philippines", "South Korea", "Malaysia",
    "Singapore", "Kazakhstan", "Turkey", "Saudi Arabia", "Israel",
    "Nepal", "Sri Lanka", "Mongolia", "Myanmar",
    # Americas (10)
    "United States", "Canada", "Mexico", "Brazil", "Argentina", "Chile",
    "Colombia", "Peru", "Cuba", "Jamaica",
    # Africa (10)
    "Egypt", "Nigeria", "Kenya", "South Africa", "Morocco", "Ethiopia",
    "Ghana", "Algeria", "Angola", "Tanzania",
    # Oceania (2)
    "Australia", "New Zealand",
]


def fetch_batch(titles: list[str]) -> dict[str, str]:
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "extracts",
        "explaintext": "1",
        "exsectionformat": "plain",
        "titles": "|".join(titles),
    }
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    # Wikipedia rate-limits bursts with HTTP 429; back off and retry
    # (honouring Retry-After) instead of failing partway through.
    for attempt in range(MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
            break
        except urllib.error.HTTPError as err:
            if err.code not in (429, 503) or attempt == MAX_RETRIES:
                raise
            retry_after = err.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 5 * 2 ** attempt
            print(f"  HTTP {err.code}, retrying in {wait}s...", end=" ", flush=True)
            time.sleep(wait)
    out = {}
    for page in data["query"]["pages"]:
        if "missing" in page:
            print(f"  MISSING: {page.get('title')}")
            continue
        out[page["title"]] = page.get("extract", "")
    return out


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = {"source": "Wikipedia plain-text extracts via the MediaWiki API",
                "license": "CC BY-SA 4.0",
                "retrieved": time.strftime("%Y-%m-%d"),
                "documents": []}
    total_bytes = 0
    for title in COUNTRIES:
        print(f"Fetching {title}...", end=" ", flush=True)
        extracts = fetch_batch([title])
        text = extracts.get(title, "")
        if not text:
            print("EMPTY - retrying once...")
            time.sleep(2)
            extracts = fetch_batch([title])
            text = extracts.get(title, "")
        fname = title.replace(" ", "_") + ".txt"
        path = os.path.join(OUT_DIR, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(title + "\n\n" + text)
        nbytes = os.path.getsize(path)
        total_bytes += nbytes
        manifest["documents"].append(
            {"title": title, "file": fname, "bytes": nbytes,
             "chars": len(text)})
        print(f"{nbytes} bytes")
        time.sleep(0.3)
    manifest["n_documents"] = len(manifest["documents"])
    manifest["total_bytes"] = total_bytes
    with open(os.path.join(OUT_DIR, "corpus.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n{manifest['n_documents']} documents, {total_bytes} bytes total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
