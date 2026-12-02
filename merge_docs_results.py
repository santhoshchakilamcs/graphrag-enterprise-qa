"""Merge the per-model docs-mode eval files into one results_docs.json.

Each run wrote its own file (same 20 questions, same rule/TF-IDF rows,
one LLM's columns). This merges the LLM columns into a single file with
all three models side by side, without re-running any eval (all three
LLM runs used greedy decoding, so merged rows equal a combined run).
Verifies the summary numbers match the source files before writing.
"""
import json

BASE = "results_docs_qwen05.json"   # has rule + tfidf + qwen-0.5b
EXTRA = {
    "qwen-1.5b": "results_docs_qwen15.json",
    "smollm2-1.7b": "results_docs_smollm2.json",
}
OUT = "results_docs.json"


def main():
    with open(BASE) as f:
        merged = json.load(f)

    for model_key, path in EXTRA.items():
        with open(path) as f:
            src = json.load(f)
        assert src["n_questions"] == merged["n_questions"] == 20
        # the fast-path rows must be identical across runs
        assert src["rule_correct"] == merged["rule_correct"] == 20
        assert src["tfidf_correct"] == merged["tfidf_correct"] == 6
        by_id = {r["id"]: r for r in src["results"]}
        for row in merged["results"]:
            s = by_id[row["id"]]
            assert s["question"] == row["question"]
            assert s["ground_truth"] == row["ground_truth"]
            for field in (f"{model_key}_answer", f"{model_key}_citation",
                          f"{model_key}_raw", f"{model_key}_correct",
                          f"{model_key}_citation_correct"):
                row[field] = s[field]
        merged["llm_models"].update(src["llm_models"])

    # verify the merged summary numbers against the source files
    n = merged["n_questions"]
    for key, model in merged["llm_models"].items():
        got = sum(1 for r in merged["results"] if r[f"{key}_correct"])
        got_cit = sum(1 for r in merged["results"] if r[f"{key}_citation_correct"])
        assert got == model["correct"], (key, got, model["correct"])
        assert got_cit == model["citation_correct"], (key, got_cit, model["citation_correct"])
        print(f"{key}: {got}/{n} exact, citations {got_cit}/{n} -- matches source file")
    print(f"rule: {merged['rule_correct']}/{n}, tfidf: {merged['tfidf_correct']}/{n}")

    with open(OUT, "w") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
