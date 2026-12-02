# Documents mode (docs mode)

GraphRAG question answering over a document corpus, alongside the
existing CSV mode (which answers from Northwind tables). Same honest
style: verified numbers only, limits stated plainly.

## Corpus

- **Source:** 60 Wikipedia country articles, plain-text extracts via
  the MediaWiki API (`action=query, prop=extracts, explaintext=1`),
  retrieved 2026-12-02. License: CC BY-SA 4.0.
- **Files:** `data_docs/` (one `.txt` per article, title on the first
  line) + `data_docs/corpus.json` (manifest with per-document sizes).
- **Size:** 60 documents, 4,846,158 bytes (~4.8 MB). Largest: Egypt
  (~103 KB). 7,225 chunks, 41,343 graph nodes, 123,870 edges.
- **Note on scale:** 60 documents is a real corpus, not a toy, but
  it is NOT a large corpus. Nothing here measures large-corpus
  behaviour (indexing time at scale, retrieval latency over millions
  of chunks, extraction cost). See "Honest limits".

## How it works

- **Ingestion** (`src/graphrag_enterprise_qa/docs_ingest.py`):
  plain text is split into ~900-character chunks (sentence-aware,
  ~120 characters of overlap), entities are extracted with rules
  (capitalised names, years), and a NetworkX `MultiDiGraph` is built
  with `Document --CONTAINS--> Chunk --MENTIONS--> Entity` edges.
- **Retrieval** (`docs_qa.py`): two stages. Stage 1 is a TF-IDF
  search over chunks. Stage 2 reranks by the entity graph: chunks
  from the document named in the question first, then chunks one
  entity-hop away, then TF-IDF score. Only chunks containing the
  intent keyword (capital, population, language, currency, area) are
  eligible, and the first three chunks of a document get a lead
  boost (headline facts live in the lead). Both choices are
  documented in the code: TF-IDF cannot match morphological
  variants ("cities" vs the query's "city"), so a chunk holding the
  answer can score 0 and never enter the pool.
- **Answering** (rule-based): intent-specific regexes run over the
  ranked chunks in order. The answer is the extracted value and the
  citation is the chunk id it came from. If nothing matches, the
  answer is "I don't know" with no citation. Nothing is invented.
- **LLM modes** (`docs_llm.py`): the model reads the question plus
  the same top-3 evidence chunks and returns a short answer plus
  "Source: [n]". The model's own answer is scored (unlike the CSV
  LLM mode, where the scored value is always the extractive graph
  value): for documents, pulling the value out of text IS the task.
  All models run on CPU in bfloat16 with greedy decoding.

## Evaluation

- **Questions:** 20 factoid questions in
  `src/graphrag_enterprise_qa/questions_docs.json` (5 capital, 3
  largest city, 4 population, 3 language, 3 currency, 2 area).
  Every ground-truth answer was verified verbatim in the corpus text
  before the eval ran. Numbers compare with tolerance (population
  5%, area 1%), so "123 million" and "123,000,000" count the same.
- **Scoring:** exact answer match AND citation accuracy (the cited
  chunk must actually contain the ground-truth answer). A right
  answer with a wrong citation scores exact=1, citation=0.
- **Runner:** `python run_docs_eval.py [--llm] [--llm-only ...]`.
  Results: `results_docs.json` (all modes in one file when run with
  `--llm`; the fast path alone writes the same file without LLM keys).

## Results (20 questions)

| Mode | Exact | Citation |
| --- | --- | --- |
| Rule-based (TF-IDF + entity graph) | 20/20 = 100% | 20/20 = 100% |
| TF-IDF only (no graph rerank) | 6/20 = 30% | 6/20 = 30% |
| LLM Qwen2.5-0.5B-Instruct | 8/20 = 40% | 4/20 = 20% |
| LLM Qwen2.5-1.5B-Instruct | 17/20 = 85% | 18/20 = 90% |
| LLM SmolLM2-1.7B-Instruct | 16/20 = 80% | 19/20 = 95% |

## Reading the result honestly

- **The rule-based 20/20 is on a closed question set.** The 20
  questions cover the six intents the parser supports, and every
  answer sits in a lead section. It says the retrieval + extraction
  pipeline is correct for these question shapes; it does not say the
  system understands arbitrary document questions. A question outside
  the covered intents returns "I don't know".
- **The graph stage is doing the work.** TF-IDF alone gets 6/20;
  adding the entity-graph rerank, document preference, keyword
  filter, and lead boost gets 20/20. The gap is retrieval, not
  extraction: the regexes are the same in both modes.
- **The 0.5B model is weak at the format, not just the facts.** It
  got the short entity answers right (French, English, Turkish,
  dinar, Chilean peso) but answered capital/population/area
  questions with the country name ("France", "Japan", "Canada") and
  almost never emitted a parseable "Source: [n]" (it writes
  "Source: France, chunk France#1" instead), so its citations are
  4/20. One telling miss: for Australia's largest city it cited the
  right chunk (Australia#2) but answered "Canberra" - the chunk
  holds both the capital and the largest city, and the model picked
  the wrong one. For Nigeria's population it returned 213,401,323,
  a real figure from the article but a different estimate than the
  lead's 242 million.
- **The 1.5B and 1.7B models are a different class from the 0.5B.**
  Qwen2.5-1.5B-Instruct scores 17/20 exact, 18/20 citations; it
  answers with the right entity instead of the country name and
  cites in the "[n]" format. Its three misses: Nigeria's population
  (213,401,323, the same wrong-estimate miss as the 0.5B, and the
  only question where all three models fail) and two answers that
  are right but formatted with an ISO code - "dinar (DZD)" and
  "Chilean peso (CLP)" - which the strict exact-match scorer counts
  as misses even though the citations are right. SmolLM2-1.7B-Instruct
  scores 16/20 exact, 19/20 citations (the best citation rate of
  any LLM mode). Its misses are all genuine value errors, not
  format errors: Brazil's capital answered as "Rio de Janeiro"
  (the former capital - the model picked the wrong entity from the
  evidence), Nigeria's population as 167.5 million and Canada's as
  37.7 million (both older estimates that appear in the articles),
  and Algeria's currency as just "DZD" (the code, not the name).
  Both models' one citation failure each came from citing a chunk
  by name ("[chunk Egypt#2]", "[France#1]") instead of "[n]".
- **Runtime (CPU, 4 cores, ~8 GB RAM):** the 0.5B eval took ~6.6
  minutes for 20 questions; the 1.5B eval ~8.4 minutes; the 1.7B
  eval ~8.4 minutes. Models load in bfloat16; peak RSS was ~1.8 GB
  (0.5B), ~3.8 GB (1.5B), ~4.2 GB (1.7B). Downloads were the slow
  part: the cell's network runs ~0.2 MB/s single-stream, so both
  ~3 GB models were fetched with 8-way parallel range requests
  (~2 MB/s aggregate) and sha256-verified against the hub blob
  hashes before loading.
- **Llama-3.2-1B-Instruct is absent for an access reason, not a
  performance reason.** Its repo is gated and returns HTTP 401
  without an accepted Meta licence, so it could not be downloaded.
  SmolLM2-1.7B-Instruct is the replacement third model.

## Honest limits

- **In-memory NetworkX only.** No Neo4j, no persistent graph store,
  no vector database. The graph is rebuilt from the documents on
  every run. It fits this corpus (41k nodes); it would not fit a
  production corpus, and nothing here measures that.
- **Rule-based entity extraction.** Capitalised names and years
  only. It misses paraphrases, coreference ("the country", "it"),
  and entities written in lowercase. Extraction quality bounds the
  graph: an entity the rules miss is invisible to traversal.
- **Closed question set.** 20 questions, six intents. Anything
  outside them returns "I don't know". Leader names, dates of
  events, and comparisons across documents are not covered.
- **Small corpus.** 60 documents, ~4.8 MB. The two-stage retrieval
  and the lead boost are tuned for articles whose headline facts
  sit in the lead; they are not validated at large-corpus scale.
- **LLM answers come from retrieved evidence, not the graph.**
  The LLM modes use TF-IDF + graph retrieval for evidence, but the
  model itself answers from text. A model that answers from memory
  is caught by the citation check, not prevented.
- **CPU only, small models.** 0.5B-1.7B instruction models in
  bfloat16. Larger models would route and extract better; the eval
  reports what these sizes do, not what the approach could do.
