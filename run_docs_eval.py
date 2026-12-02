#!/usr/bin/env python3
"""Run the documents-mode evaluation and write results_docs.json.

Usage:
    python run_docs_eval.py [--data-dir data_docs] [--llm] [--llm-only 0.5b,1.5b,smollm2]

By default this runs the fast path only: rule-based documents QA
(TF-IDF retrieval + entity-graph rerank + regex extraction) and the
TF-IDF-only baseline. --llm adds the LLM modes (Qwen2.5-0.5B-Instruct,
Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct on CPU, bfloat16, greedy;
models download into ~/.cache/huggingface once). --llm-only limits
the run to a subset, e.g. --llm-only 0.5b.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from graphrag_enterprise_qa.docs_eval import run_docs_eval  # noqa: E402
from graphrag_enterprise_qa.docs_ingest import build_docs_graph, graph_stats, load_documents  # noqa: E402
from graphrag_enterprise_qa.docs_llm import DOC_LLM_MODELS, load_docs_llm  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the documents-mode evaluation.")
    parser.add_argument("--data-dir", default="data_docs", help="Directory holding the .txt documents.")
    parser.add_argument("--out", default="results_docs.json", help="Where to write the results JSON.")
    parser.add_argument("--llm", action="store_true", help="Also run the LLM modes.")
    parser.add_argument("--llm-only", default=None,
                        help="Comma-separated subset of LLM labels to run (e.g. '0.5b,1.5b').")
    args = parser.parse_args()

    documents = load_documents(args.data_dir)
    graph, chunks = build_docs_graph(documents)
    stats = graph_stats(graph)
    print(f"Corpus: {len(documents)} documents, {len(chunks)} chunks")
    print(f"Graph: {stats['total_nodes']} nodes, {stats['total_edges']} edges")
    for node_type, count in stats["nodes"].items():
        print(f"  {node_type}: {count}")
    for edge_type, count in stats["edges"].items():
        print(f"  {edge_type}: {count}")

    llms: dict = {}
    if args.llm:
        wanted = None
        if args.llm_only:
            wanted = {w.strip() for w in args.llm_only.split(",")}
        for label, model_name in DOC_LLM_MODELS:
            if wanted is not None and label not in wanted:
                continue
            print(f"\nLoading {label} ({model_name})...")
            llms[label] = load_docs_llm(model_name)
            if llms[label] is None:
                print(f"  {label}: FAILED to load - recorded as not run, not as zero.")
                llms[label] = None
        # Free each model after its run happens inside run_docs_eval;
        # models stay loaded for the whole eval by design (one load).
    summary = run_docs_eval(args.data_dir, llms=llms if args.llm else None)

    print()
    print(f"{'id':<5}{'question':<46}{'truth':<26}{'rule':<22}{'tfidf':<14}")
    for row in summary["results"]:
        mark_r = "OK " if row["rule_correct"] else "MISS"
        mark_t = "OK " if row["tfidf_correct"] else "MISS"
        print(f"{row['id']:<5}{row['question'][:44]:<46}{str(row['ground_truth'])[:24]:<26}"
              f"{mark_r} {str(row['rule_answer'])[:18]:<20}{mark_t} {str(row['tfidf_answer'])[:12]:<12}")
        for label, _ in DOC_LLM_MODELS:
            if f"{label}_answer" in row and row.get(f"{label}_answer") is not None:
                mark = "OK " if row[f"{label}_correct"] else "MISS"
                print(f"      [{label}] {mark} {str(row[f'{label}_answer'])[:40]}"
                      f" (citation {'OK' if row[f'{label}_citation_correct'] else 'BAD'})")
    print()
    print(f"Rule-based (TF-IDF + graph):  {summary['rule_correct']}/{summary['n_questions']} "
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
