"""Generate papers-mode result visualizations from results_papers.json.

Outputs (all plain text, safe for the GitHub push path which accepts
text files only - no PNG/JPEG anywhere):
  results_papers/accuracy_comparison.svg   grouped bars, exact + citation
  results_papers/per_question_correctness.svg  two heatmaps: exact, citation
  results_papers/report.html               self-contained HTML report (SVGs inlined)

Mirrors make_docs_visuals.py in style: same palette family, same
heatmap colours/marks, svg.fonttype = "none" so text stays as
<text> elements in the SVG (searchable).

Regenerate after any papers eval run:
    python run_papers_eval.py --llm
    python make_papers_visuals.py
"""

from __future__ import annotations

import html
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb

# Text stays as <text> elements in the SVG (searchable).
matplotlib.rcParams["svg.fonttype"] = "none"

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.join(PROJECT_DIR, "results_papers.json")
OUT_DIR = os.path.join(PROJECT_DIR, "results_papers")

# (key prefix, short label, colour) - same palette family as make_visuals.py.
MODES = [
    ("rule", "Rule-based (graph reasoning)", "#2c7fb0"),
    ("qwen-1.5b", "LLM Qwen2.5-1.5B-Instruct", "#41b6c4"),
    ("smollm2-1.7b", "LLM SmolLM2-1.7B-Instruct", "#7fcdbb"),
    ("qwen-0.5b", "LLM Qwen2.5-0.5B-Instruct", "#fdae61"),
    ("tfidf", "TF-IDF only (no graph)", "#d73027"),
]


def _lighten(hex_color: str, amount: float = 0.55) -> str:
    """Mix a colour toward white so the citation bar reads as the same
    mode, lighter. `amount` is the fraction of white mixed in."""
    r, g, b = to_rgb(hex_color)
    r = r + (1.0 - r) * amount
    g = g + (1.0 - g) * amount
    b = b + (1.0 - b) * amount
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def load_results(path: str = RESULTS_JSON) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def modes_from(summary: dict) -> list[dict]:
    """Modes present in this results file, with scores recomputed from
    the per-question rows (never trusted from top-level totals)."""
    rows = summary["results"]
    total = summary["n_questions"]
    found = []
    for key, label, color in MODES:
        if not rows or f"{key}_answer" not in rows[0]:
            continue
        exact = sum(1 for r in rows if r.get(f"{key}_correct"))
        citation = sum(1 for r in rows if r.get(f"{key}_citation_correct"))
        found.append(
            {
                "key": key,
                "label": label,
                "color": color,
                "exact": exact,
                "citation": citation,
                "total": total,
            }
        )
    return found


def accuracy_chart(modes: list[dict], out_path: str) -> None:
    # Groups sorted by exact accuracy, best first.
    ordered = sorted(modes, key=lambda m: m["exact"], reverse=True)
    n = len(ordered)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    y = list(range(n))
    height = 0.34
    exact_vals = [m["exact"] / m["total"] * 100 for m in ordered]
    cit_vals = [m["citation"] / m["total"] * 100 for m in ordered]
    exact_colors = [m["color"] for m in ordered]
    cit_colors = [_lighten(m["color"]) for m in ordered]
    ax.barh([v + height / 2 for v in y], exact_vals,
            height=height, color=exact_colors, label="Exact answer")
    ax.barh([v - height / 2 for v in y], cit_vals,
            height=height, color=cit_colors, label="Citation")
    ax.set_yticks(y)
    ax.set_yticklabels([m["label"] for m in ordered], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Correct out of 20 questions (%)")
    ax.set_title(
        "Papers mode - accuracy comparison (20 questions)"
    )
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=9)
    for i, m in enumerate(ordered):
        ax.text(
            exact_vals[i] + 1.5, i + height / 2,
            f"{m['exact']}/{m['total']} ({exact_vals[i]:.0f}%)",
            va="center", ha="left", fontsize=9,
        )
        ax.text(
            cit_vals[i] + 1.5, i - height / 2,
            f"{m['citation']}/{m['total']} ({cit_vals[i]:.0f}%)",
            va="center", ha="left", fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def correctness_heatmaps(summary: dict, modes: list[dict], out_path: str) -> None:
    """Two stacked heatmaps in one figure, one per scored dimension.
    Same convention as the tables-mode chart: green = correct,
    orange = wrong, with a white check/cross in every cell."""
    rows = summary["results"]
    short_labels = {
        "rule": "Rule-based",
        "qwen-1.5b": "Qwen 1.5B",
        "smollm2-1.7b": "SmolLM2 1.7B",
        "qwen-0.5b": "Qwen 0.5B",
        "tfidf": "TF-IDF only",
    }
    labels = [short_labels[m["key"]] for m in modes]
    keys = [m["key"] for m in modes]
    exact_matrix = [
        [1 if r.get(f"{k}_correct") else 0 for k in keys] for r in rows
    ]
    citation_matrix = [
        [1 if r.get(f"{k}_citation_correct") else 0 for k in keys] for r in rows
    ]
    cmap = ListedColormap(["#fdae61", "#1a9850"])
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 13.0))
    for ax, matrix, title in [
        (axes[0], exact_matrix, "Per-question correctness - exact answer (green = correct, orange = wrong)"),
        (axes[1], citation_matrix, "Per-question correctness - citation (green = correct, orange = wrong/missing)"),
    ]:
        ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r["id"] for r in rows], fontsize=9)
        ax.set_title(title, fontsize=11)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(
                    j, i, "\u2713" if value else "\u2717",
                    ha="center", va="center", color="white", fontsize=11,
                )
        ax.set_xticks([x - 0.5 for x in range(1, len(labels))], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def _svg_inline(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _cell(row: dict, key: str) -> str:
    """One per-question table cell: exact mark + answer, then the
    citation status with the cited chunk id."""
    answer = row.get(f"{key}_answer", "-")
    if answer is None:
        answer = "-"
    exact_ok = row.get(f"{key}_correct")
    cit_ok = row.get(f"{key}_citation_correct")
    citation = row.get(f"{key}_citation")
    exact_cls = "ok" if exact_ok else "bad"
    exact_mark = "\u2713" if exact_ok else "\u2717"
    cit_cls = "ok" if cit_ok else "bad"
    cit_mark = "\u2713" if cit_ok else "\u2717"
    cit_text = html.escape(str(citation)) if citation else "no citation"
    return (
        f'<td class="{exact_cls}">{exact_mark} {html.escape(str(answer))}'
        f'<br><span class="small {cit_cls}">citation {cit_mark} {cit_text}</span></td>'
    )


# Filled in from the actual per-question rows of results_papers.json.
HONEST_READING = """<ul>
<li>The rule-based 20/20 is on a closed question set: the 20
questions cover the six intents the solver supports, and every
answer is derivable from the extracted graph. It does not say the
system understands arbitrary paper questions; anything outside the
six intents returns "I don't know".</li>
<li>The graph stage does the work. TF-IDF with table parsing gets
5/20: the single-table comparisons where the question names the
paper, dataset, and metric outright. Everything needing a citation
edge, a dataset set, or a second hop gets "I don't know".</li>
<li>No LLM gets any comparison, best-pick, exclusion, or cites-who
question right (0/15 on comparisons, 0/6 on best-pick, 0/9 on
exclusion, 0/6 on cites-who). All five LLM exact hits are title
lookups (identify/lineage). The failures are in the reasoning step,
not in finding the evidence: Qwen2.5-1.5B cites the right chunk on
13/20 questions but still scores 2/20 exact.</li>
<li>Arithmetic defeats all three models. On the table comparisons
they get the right winner but the wrong difference (Qwen 1.5B: p10
"Self-CRAG by 0.7 points" instead of 2.0, p12 "by 0.7 points"
instead of 1.0, p13 "by 0.3 points" instead of 12.9), or the wrong
winner and the wrong difference (Qwen 0.5B: p09 "Self-CRAG by 1
point" instead of "CRAG by 5.9 points"; SmolLM2: p12/p13 "IRCoT +
HippoRAG (Contriever) by 5 points"). For the margin difference
(p11), all three return one of the margins instead of subtracting
("20.0 points" / "20.0%" / "20.0% points").</li>
<li>Set operations defeat all three models. For exclusion questions
they list the datasets instead of the method (SmolLM2 p16), list
both datasets instead of the difference (Qwen 1.5B p08), or answer
with the paper title instead of the method name (Qwen 1.5B p14/p15).
For the cites-who list (p20), Qwen 1.5B lists author names instead
of paper titles, and SmolLM2 lists four titles including "Self-RAG"
itself while missing KG-Retriever and Think-on-Graph 2.0.</li>
<li>Counting is guessing, not counting. For "how many papers cite
GraphRAG" (answer 20), Qwen 0.5B answers "Points", Qwen 1.5B "1
point", SmolLM2 "3 points". Each model reports a number near what
it saw in its evidence instead of counting the graph.</li>
<li>The 0.5B model also fails on format: it echoes the method name
(p20: "Self-rag" eight times), appends chunk ids to answers (p02),
and drops part of a method name (p12). Its one exact hit (p05,
RAPTOR) has a bad citation.</li>
<li>Numeric comparisons live inside single papers' tables. Only the
CRAG and HippoRAG tables parse, so every comparison and best-pick
question is within one paper's table, not a cross-paper
same-(dataset, metric) comparison.</li>
<li>Llama-3.2-1B-Instruct is absent for an access reason, not a
performance reason: its repo is gated (HTTP 401 without an
accepted Meta licence), so it could not be downloaded.</li>
</ul>"""


def html_report(summary: dict, modes: list[dict], out_path: str,
                svg_paths: dict[str, str]) -> None:
    rows = summary["results"]
    corpus = summary.get("corpus", {})
    graph = corpus.get("graph_stats", {})
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        "<title>GraphRAG Enterprise QA - papers mode results</title>",
        "<style>",
        "body{font-family:system-ui,sans-serif;max-width:960px;margin:2em auto;"
        "padding:0 1em;color:#222}",
        "table{border-collapse:collapse;width:100%;font-size:14px}",
        "th,td{border:1px solid #ccc;padding:6px 8px;text-align:left;vertical-align:top}",
        "th{background:#f0f0f0}",
        ".ok{color:#1a9850;font-weight:bold}.bad{color:#d73027;font-weight:bold}",
        ".small{font-size:12px;font-weight:normal}",
        "svg{max-width:100%;height:auto}",
        "</style></head><body>",
        "<h1>GraphRAG Enterprise QA - papers mode results</h1>",
        "<p>20 tough, indirect questions over 60 arXiv papers on "
        "retrieval-augmented generation, knowledge-graph QA, and "
        f"GraphRAG ({corpus.get('n_chunks', '?')} chunks, "
        f"{graph.get('total_nodes', '?')} graph nodes, "
        f"{graph.get('total_edges', '?')} edges). Every ground-truth "
        "answer was verified verbatim in the corpus text before the "
        "eval ran. No question asks directly for a fact stated in one "
        "place: each one forces reasoning across the graph (identify a "
        "paper from a description, follow a citation chain, compare two "
        "reported numbers and subtract, exclude a dataset, pick the "
        "best reported score, count or list the papers that cite one). "
        "Each system is scored two ways: the exact answer, and whether "
        "the cited passage actually supports it.</p>",
        "<h2>Results</h2>",
        "<table><tr><th>Mode</th><th>Exact answer</th><th>Citation</th></tr>",
    ]
    for m in modes:
        parts.append(
            f"<tr><td>{html.escape(m['label'])}</td>"
            f"<td>{m['exact']}/{m['total']} ({m['exact'] / m['total'] * 100:.0f}%)</td>"
            f"<td>{m['citation']}/{m['total']} ({m['citation'] / m['total'] * 100:.0f}%)</td></tr>"
        )
    parts.append("</table>")
    parts.append("<h2>Accuracy comparison</h2>")
    parts.append(_svg_inline(svg_paths["accuracy"]))
    parts.append("<h2>Per-question correctness</h2>")
    parts.append(_svg_inline(svg_paths["heatmap"]))
    parts.append("<h2>Per-question results</h2>")
    parts.append(
        "<table><tr><th>ID</th><th>Question</th><th>Ground truth</th>"
        + "".join(f"<th>{html.escape(m['label'])}</th>" for m in modes)
        + "</tr>"
    )
    for row in rows:
        cells = [f"<td>{row['id']}</td>",
                 f"<td>{html.escape(row['question'])}</td>",
                 f"<td>{html.escape(str(row['ground_truth']))}</td>"]
        for m in modes:
            cells.append(_cell(row, m["key"]))
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</table>")
    parts.append("<h2>Reading the result honestly</h2>")
    parts.append(HONEST_READING)
    parts.append("</body></html>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    results_path = args[0] if args else RESULTS_JSON
    summary = load_results(results_path)
    modes = modes_from(summary)
    os.makedirs(OUT_DIR, exist_ok=True)
    accuracy_path = os.path.join(OUT_DIR, "accuracy_comparison.svg")
    heatmap_path = os.path.join(OUT_DIR, "per_question_correctness.svg")
    report_path = os.path.join(OUT_DIR, "report.html")
    accuracy_chart(modes, accuracy_path)
    correctness_heatmaps(summary, modes, heatmap_path)
    html_report(summary, modes, report_path,
                {"accuracy": accuracy_path, "heatmap": heatmap_path})
    for m in modes:
        print(f"{m['label']}: exact {m['exact']}/{m['total']}, "
              f"citation {m['citation']}/{m['total']}")
    print(f"wrote {accuracy_path}")
    print(f"wrote {heatmap_path}")
    print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
