"""LLM answering for documents mode.

Each model reads the question plus the same retrieved evidence
chunks the rule-based mode uses (docs_qa.retrieve_evidence) and
returns a short answer plus a citation ("Source: [n]"). The model's
own answer is scored - for documents, pulling the value out of text
IS the task, so unlike the CSV LLM mode the scored value is not the
rule-based extraction. A model that answers from memory instead of
the evidence is caught by the citation check: the cited chunk must
actually contain the ground-truth answer.

Models run on CPU in bfloat16 with greedy decoding (deterministic),
mirroring llm.py's LLMRouter. Generations are short (max 64 new
tokens): the answer is one phrase, not an essay.
"""

from __future__ import annotations

import re

from .docs_qa import retrieve_evidence

# Models actually used in the docs-mode eval (see docs_mode.md for
# why Llama-3.2-1B-Instruct is absent: its repo is gated and returns
# 401 without an accepted Meta licence).
DOC_LLM_MODELS = [
    ("qwen-0.5b", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
]


def _answer_prompt(question: str, chunks: list[dict]) -> str:
    evidence = "\n\n".join(
        f"[{i + 1}] (from {c['doc']}, chunk {c['chunk_id']}): {c['text']}"
        for i, c in enumerate(chunks)
    )
    return (
        "Answer the question using ONLY the evidence below. Reply with "
        "the short answer value and nothing else on the first line, "
        "then the chunk it came from on the second line.\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Format:\n"
        "Answer: <short answer>\n"
        "Source: [n]\n"
    )


class DocsLLM:
    """A small instruction-tuned model on CPU, greedy decoding."""

    def __init__(self, model_name: str, max_new_tokens: int = 64):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(0)
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16
        )
        self.model.eval()

    def _generate(self, system: str, user: str) -> str | None:
        import torch

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


def _parse_answer(raw: str | None, chunks: list[dict]) -> tuple[str, str | None]:
    """Parse 'Answer: X' + 'Source: [n]' out of a generation."""
    if not raw:
        return "I don't know", None
    answer = None
    source = None
    m = re.search(r"Answer:\s*(.+)", raw)
    if m:
        answer = m.group(1).strip().split("\n")[0].strip()
    m = re.search(r"Source:\s*\[(\d+)\]", raw)
    if m:
        n = int(m.group(1))
        if 1 <= n <= len(chunks):
            source = chunks[n - 1]["chunk_id"]
    if not answer:
        # Fallback: first non-empty line, if it looks like an answer.
        lines = [ln.strip() for ln in raw.split("\n") if ln.strip()]
        answer = lines[0] if lines else "I don't know"
    return answer, source


def answer_with_llm(question: str, index, llm: DocsLLM) -> dict:
    """Answer one question from retrieved evidence via the LLM."""
    evidence = retrieve_evidence(question, index, top_k=3)
    try:
        raw = llm._generate(
            "You answer questions using only the evidence given. "
            "Short answers, no extra facts.",
            _answer_prompt(question, evidence),
        )
    except Exception:
        raw = None
    answer, citation = _parse_answer(raw, evidence)
    return {"answer": answer, "citation": citation,
            "evidence": [c["chunk_id"] for c in evidence], "raw": raw}


def load_docs_llm(model_name: str) -> DocsLLM | None:
    """Load one docs-mode model, or None (with a printed reason)."""
    try:
        router = DocsLLM(model_name)
    except Exception as e:  # noqa: BLE001 - download / load can fail many ways
        print(f"LLM unavailable: could not load {model_name}: {e}")
        return None
    print(f"LLM loaded: {model_name}")
    return router
