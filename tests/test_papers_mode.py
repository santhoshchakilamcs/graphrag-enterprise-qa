"""Tests for papers mode (AI research papers QA over arXiv).

The rule-based solver must answer all 20 tough, indirect questions
exactly, with a citation that supports each answer. The TF-IDF
baseline must stay weak: it can only do single-table lookups, never
multi-hop reasoning. Totals in the results JSON must recompute from
the per-question rows.
"""

import json
import os

import pytest

from graphrag_enterprise_qa.papers_eval import (
    answers_match_papers,
    citation_contains_papers,
    load_papers_questions,
    run_papers_eval,
)
from graphrag_enterprise_qa.papers_ingest import (
    build_papers_graph,
    load_papers,
)
from graphrag_enterprise_qa.papers_qa import (
    PapersIndex,
    answer_papers_question,
    answer_papers_question_tfidf_only,
)

PROJECT_DIR = os.path.join(os.path.dirname(__file__), "..")
RESULTS_JSON = os.path.join(PROJECT_DIR, "results_papers.json")


@pytest.fixture(scope="module")
def papers_index():
    papers = load_papers(os.path.join(PROJECT_DIR, "data_papers"))
    graph, chunks, facts = build_papers_graph(papers)
    return PapersIndex(graph, chunks, facts, papers)


@pytest.fixture(scope="module")
def questions():
    return load_papers_questions()


def test_rule_based_answers_all_twenty(questions, papers_index):
    for item in questions:
        out = answer_papers_question(item, papers_index)
        assert out["answer"] == item["ground_truth"], (
            item["id"], out["answer"], item["ground_truth"])
        assert out["citation"], item["id"]


def test_rule_based_citations_support_answers(questions, papers_index):
    for item in questions:
        out = answer_papers_question(item, papers_index)
        chunk = papers_index.chunk(out["citation"])
        assert chunk is not None, item["id"]
        assert citation_contains_papers(chunk, item, papers_index), (
            item["id"], out["citation"], item["ground_truth"])


def test_tfidf_baseline_cannot_do_multi_hop(questions, papers_index):
    correct = 0
    for item in questions:
        out = answer_papers_question_tfidf_only(item, papers_index)
        if out["answer"] == item["ground_truth"]:
            correct += 1
            # The only questions TF-IDF may get are single-table
            # numeric lookups, never identify/lineage/exclusion/cites.
            assert item["intent"] in ("compare_numbers", "best_pick"), item["id"]
    assert 0 < correct <= 8, correct


def test_eval_totals_recompute_from_rows():
    summary = run_papers_eval(os.path.join(PROJECT_DIR, "data_papers"))
    rows = summary["results"]
    assert summary["n_questions"] == len(rows) == 20
    assert summary["rule_correct"] == sum(
        r["rule_correct"] for r in rows)
    assert summary["rule_citation_correct"] == sum(
        r["rule_citation_correct"] for r in rows)
    assert summary["tfidf_correct"] == sum(
        r["tfidf_correct"] for r in rows)
    assert summary["tfidf_citation_correct"] == sum(
        r["tfidf_citation_correct"] for r in rows)


def test_results_json_matches_fresh_run():
    if not os.path.exists(RESULTS_JSON):
        pytest.skip("results_papers.json not written yet")
    with open(RESULTS_JSON, encoding="utf-8") as f:
        saved = json.load(f)
    fresh = run_papers_eval(os.path.join(PROJECT_DIR, "data_papers"))
    assert saved["rule_correct"] == fresh["rule_correct"]
    assert saved["rule_citation_correct"] == fresh["rule_citation_correct"]
    assert saved["tfidf_correct"] == fresh["tfidf_correct"]
    for saved_row, fresh_row in zip(saved["results"], fresh["results"]):
        assert saved_row["rule_answer"] == fresh_row["rule_answer"]
        assert saved_row["tfidf_answer"] == fresh_row["tfidf_answer"]


def test_compare_scoring_needs_winner_and_difference():
    item = {"kind": "compare",
            "ground_truth": "CRAG by 5.9 points"}
    assert answers_match_papers("CRAG by 5.9 points", item)
    assert answers_match_papers("CRAG by 5.8 points", item)  # within 5%
    assert not answers_match_papers("Self-CRAG by 5.9 points", item)
    assert not answers_match_papers("CRAG by 9.0 points", item)


def test_set_scoring_is_order_insensitive_but_exact():
    item = {"kind": "set", "ground_truth": "Alpha Paper; Beta Paper"}
    assert answers_match_papers("Beta Paper; Alpha Paper", item)
    assert not answers_match_papers("Alpha Paper", item)
    assert not answers_match_papers("Alpha Paper; Beta Paper; Gamma", item)


def test_number_scoring_uses_five_percent_tolerance():
    item = {"kind": "number", "ground_truth": "13.0 points",
            "value": 13.0, "tolerance": 0.05}
    assert answers_match_papers("13.0 points", item)
    assert answers_match_papers("13.5 points", item)
    assert not answers_match_papers("14.0 points", item)
