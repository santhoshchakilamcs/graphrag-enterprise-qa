#!/usr/bin/env python3
"""Run the papers-mode evaluation and write results_papers.json.

Usage:
    python run_papers_eval.py [--data-dir data_papers] [--llm] [--llm-only 0.5b,1.5b,smollm2]

By default this runs the fast path only: rule-based papers QA
(graph reasoning over methods, datasets, citations, and reported
results) and the TF-IDF-only baseline. --llm adds the LLM modes
(Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct
on CPU, bfloat16, greedy; models download into ~/.cache/huggingface
once). --llm-only limits the run to a subset, e.g. --llm-only 0.5b.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from graphrag_enterprise_qa.papers_eval import run_papers_eval  # noqa: E402
from graphrag_enterprise_qa.papers_ingest import build_papers_graph, graph_stats, load_papers  # noqa: E402
from graphrag_enterprise_qa.papers_llm import PAPERS_LLM_MODELS, load_papers_llm  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the papers-mode evaluation.")
    parser.add_argument("--data-dir", default="data_papers", help="Directory holding the .txt papers.")
    parser.add_argument("--out", default="results_papers.json", help="Where to write the results JSON.")
    parser.add_argument("--llm", action="store_true", help="Also run the LLM modes.")
    parser.add_argument("--llm-only", default=None,
                        help="Comma-separated subset of LLM labels to run (e.g. '0.5b,1.5b').")
    args = parser.parse_args()

    papers = load_papers(args.data_dir)
    graph, chunks, facts = build_papers_graph(papers)
    stats = graph_stats(graph)
    print(f"Corpus: {len(papers)} papers, {len(chunks)} chunks")
    print(f"Graph: {stats['total_nodes']} nodes, {stats['total_edges']} edges")
    for node_type, count in stats["nodes"].items():
        print(f"  {node_type}: {count}")
    for edge_type, count in stats["edges"].items():
        print(f"  {edge_type}: {count}")
    print(f"Results extracted: {sum(len(f['results']) for f in facts.values())}")

    llms: dict = {}
    if args.llm:
        wanted = None
        if args.llm_only:
            wanted = {w.strip() for w in args.llm_only.split(",")}
        for label, model_name in PAPERS_LLM_MODELS:
            if wanted is not None and label not in wanted:
                continue
            print(f"\nLoading {label} ({model_name})...")
            llms[label] = load_papers_llm(model_name)
            if llms[label] is None:
                print(f"  {label}: FAILED to load - recorded as not run, not as zero.")
                llms[label] = None
    summary = run_papers_eval(args.data_dir, llms=llms if args.llm else None)

    print()
    print(f"{'id':<5}{'question':<46}{'truth':<26}{'rule':<22}{'tfidf':<14}")
    for row in summary["results"]:
        mark_r = "OK " if row["rule_correct"] else "MISS"
        mark_t = "OK " if row["tfidf_correct"] else "MISS"
        print(f"{row['id']:<5}{row['question'][:44]:<46}{str(row['ground_truth'])[:24]:<26}"
              f"{mark_r} {str(row['rule_answer'])[:18]:<20}{mark_t} {str(row['tfidf_answer'])[:12]:<12}")
        for label, _ in PAPERS_LLM_MODELS:
            if f"{label}_answer" in row and row.get(f"{label}_answer") is not None:
                mark = "OK " if row[f"{label}_correct"] else "MISS"
                print(f"      [{label}] {mark} {str(row[f'{label}_answer'])[:60]}"
                      f" (citation {'OK' if row[f'{label}_citation_correct'] else 'BAD'})")
    print()
    print(f"Rule-based (graph reasoning): {summary['rule_correct']}/{summary['n_questions']} "
          f"= {summary['rule_accuracy']:.1%}  (citations {summary['rule_citation_correct']}/{summary['n_questions']})")
    print(f"TF-IDF only:                   {summary['tfidf_correct']}/{summary['n_questions']} "
          f"= {summary['tfidf_accuracy']:.1%}  (citations {summary['tfidf_citation_correct']}/{summary['n_questions']})")
    if "llm_models" in summary:
        for label, info in summary["llm_models"].items():
            if not info["loaded"]:
                print(f"LLM {label}: NOT RUN (failed to load)")
            else:
                print(f"LLM {label} ({info['model_name']}): {info['correct']}/{summary['n_questions']} "
                      f"= {info['accuracy']:.1%}  (citations {info['citation_correct']}/{summary['n_questions']})")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
