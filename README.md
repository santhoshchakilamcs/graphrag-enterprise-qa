# GraphRAG Enterprise QA

GraphRAG question answering in two modes, each compared honestly against retrieval baselines:

- **Tables mode:** answers business questions over ERP-style sales data (Northwind) by building a knowledge graph from the tables and traversing it. Totals, counts and rankings are computed over the whole dataset instead of a retrieved sample.
- **Documents mode:** answers factual questions over 60 Wikipedia country articles. TF-IDF retrieval is reranked by an entity graph, the answer is extracted from the text, and every answer cites the passage it came from.

Both modes are rule-based by default (no model download, extractive answers, "I don't know" instead of a guess). Opt-in LLM modes run small instruction models on CPU. A FastAPI website lets you ask either mode and see the evidence and the subgraph behind each answer.

| Mode | GraphRAG (rule-based) | Best LLM mode | Retrieval baseline |
|---|---|---|---|
| Tables (20 business questions) | **20/20** | 18/20 (Qwen2.5-0.5B) | 5/20 (TF-IDF), 4/20 (embeddings) |
| Documents (20 factoid questions) | **20/20** exact, **20/20** citations | 17/20 exact, 18/20 citations (Qwen2.5-1.5B) | 6/20 (TF-IDF only) |

Both are closed question sets; see [Honest limits](#honest-limits).

## Try it

Run the website from the published image (amd64 and arm64):

```bash
docker run --rm -p 8000:8000 ghcr.io/santhoshchakilamcs/graphrag-enterprise-qa:latest
```

Or build and run it from this repo:

```bash
docker build -t graphrag-qa .
docker run --rm -p 8000:8000 graphrag-qa
```

Or run it without Docker:

```bash
python3 -m venv app/.venv && source app/.venv/bin/activate
pip install -r app/requirements.txt
python -m uvicorn app.main:app --port 8000
```

Then open http://localhost:8000. The container uses about 390 MB of memory with both modes loaded.

## Website

`app/` is a FastAPI + Jinja2 site over the real rule-based systems. Every answer is computed live.

| Page | What it does |
|---|---|
| `/` | Overview of both modes, headline results, honest limits |
| `/ask` | **Tables mode.** Ask a business question; see the answer, parsed intent and entities, evidence, latency, and the subgraph the answer was computed from |
| `/documents` | **Documents mode.** Ask about a country's capital, largest city, population, language, currency or area; see the extracted answer, the three ranked evidence passages (cited one outlined, answer highlighted) and the Article → Passage → Entity graph |
| `/explore` | Search any customer, product, supplier, employee, category or shipper and click through its neighbors |
| `/benchmark` | Both evals, question by question, ground truth vs every system |
| `/docs` | Interactive API docs (`/api/ask`, `/api/documents/ask`, `/api/search`, `/api/entity/…` and more) |

Details: [app/README.md](app/README.md).

## Tables mode (Northwind)

### Data

Northwind Traders sample data — the classic ERP-style dataset:
customers, orders, order details, products, suppliers, employees,
categories, shippers. The CSVs live in `data/` (220 KB total) and come
from the public Northwind CSV mirror in the
[graphql-compose examples repo](https://github.com/graphql-compose/graphql-compose-examples/tree/master/examples/northwind/data/csv).

**Northwind is a sample dataset, NOT real SAP data.** Nothing here
touches SAP systems, S/4HANA, or SuccessFactors, and no claim is made
about SAP data. It is used because its schema looks like ERP data
(orders, products, suppliers, employees) and it is small enough to
run anywhere.

### What is built

**Knowledge graph** (`src/graphrag_enterprise_qa/graph_build.py`):
a NetworkX `MultiDiGraph` with 1,047 nodes and 4,799 edges.

| Node type | Count | Edge type | Count |
|---|---|---|---|
| Customer | 91 | PLACED (Customer → Order) | 830 |
| Product | 77 | CONTAINS (Order → Product) | 2,155 |
| Supplier | 29 | SUPPLIED_BY (Product → Supplier) | 77 |
| Employee | 9 | MANAGED_BY (Order → Employee) | 830 |
| Category | 8 | IN_CATEGORY (Product → Category) | 77 |
| Order | 830 | SHIPPED_BY (Order → Shipper) | 830 |
| Shipper | 3 | | |

Order lines carry `line_total_cents` (integer cents — money is never
summed in floats, so totals are exact to the cent).

**GraphRAG QA** (`src/graphrag_enterprise_qa/qa.py`): rule-based
entity extraction (names matched against the graph), intent detection
from keywords, then 1–2 hop traversal and aggregation. Example:
"Which supplier provides the most products in the Beverages category?"
→ find the Beverages category node → its 12 products via
`IN_CATEGORY` → their suppliers via `SUPPLIED_BY` → count → max
(Bigfoot Breweries, 3). Answers come with evidence lines describing
the traversal.

**LLM mode** (`src/graphrag_enterprise_qa/llm.py`, opt-in): the same
traversal, but Qwen2.5-0.5B-Instruct (Hugging Face, CPU, greedy
decoding) routes each question to an intent + entity names, and
composes the final answer as one natural-language sentence from the
extractive answer + evidence. The LLM output is validated against
the known intents and the graph's entity names; anything invalid
falls back to the rule-based parser. The scored answer is always the
extractive graph value — a composed sentence that drops the value is
reported, not scored.

**Baseline (TF-IDF)** (`src/graphrag_enterprise_qa/baseline.py`): every CSV row
flattened to one text chunk (3,202 chunks), TF-IDF retrieval
(top-50), and the answer extracted from those chunks only — by
counting mentions or summing numbers found in them. It shares the
question parser with GraphRAG, so the comparison isolates retrieval
vs graph traversal. It never sees the graph, so it cannot aggregate
over the full dataset.

**Baseline (embedding RAG)** (`src/graphrag_enterprise_qa/embedding_baseline.py`):
the same chunks, top-50, and answer handlers as the TF-IDF baseline,
but retrieval is dense embedding cosine similarity with
sentence-transformers all-MiniLM-L6-v2. The only difference is the
retriever, so the comparison isolates sparse vs dense retrieval.

**Evaluation** (`src/graphrag_enterprise_qa/eval.py`): 20 business
questions in `src/graphrag_enterprise_qa/questions.json`. Ground truth
is computed from the CSVs with pandas at run time — never hard-coded,
never read from either system. Money is compared to the cent, counts
exactly, lists as sets.

### Results

Measured by `python run_eval.py --llm --embedding` on 20 questions.
Every number below comes from a run of the code — see `results.json`
for the full per-question output, `verify_results.py` to reproduce
it, and `results/report.html` for the full report with charts.

- GraphRAG: 20/20 = 100.0%
- GraphRAG (LLM mode): 18/20 = 90.0%
- Baseline (TF-IDF): 5/20 = 25.0%
- Baseline (embedding RAG): 4/20 = 20.0%

![Accuracy comparison](results/accuracy_comparison.svg)

![Per-question correctness](results/per_question_correctness.svg)

| # | Question | Ground truth | GraphRAG | GraphRAG (LLM mode) | Baseline (embedding RAG) | Baseline (TF-IDF) |
|---|---|---|---|---|---|---|
| q01 | Which supplier provides the most products in the Beverages category? | Bigfoot Breweries | ✓ | ✓ | ✗ Exotic Liquids | ✗ (no answer) |
| q02 | Which supplier provides the most products in the Seafood category? | Svensk Sjöföda AB | ✓ | ✓ | ✗ (no answer) | ✗ New England Seafood Cannery |
| q03 | Which employee handled the most orders in 1997? | Margaret Peacock | ✓ | ✓ | ✗ Janet Leverling | ✗ Janet Leverling |
| q04 | Which employee handled the most orders in 1996? | Margaret Peacock | ✓ | ✓ | ✗ Janet Leverling | ✓ |
| q05 | What is the total revenue from the Beverages category? | $267,868.18 | ✓ | ✓ | ✗ $19,896.19 | ✗ $14,499.39 |
| q06 | What is the total revenue from the Dairy Products category? | $234,507.29 | ✓ | ✓ | ✗ $47,715.20 | ✗ $14,086.87 |
| q07 | Which customer placed the most orders? | Save-a-lot Markets | ✓ | ✓ | ✓ | ✗ (no answer) |
| q08 | Which customer generated the most revenue? | QUICK-Stop | ✓ | ✓ | ✗ Save-a-lot Markets | ✓ |
| q09 | Which product generated the highest revenue? | Côte de Blaye | ✓ | ✓ | ✗ Tarte au sucre | ✗ Konbu |
| q10 | Which category has the most products? | Confections | ✓ | ✓ | ✓ | ✗ Dairy Products |
| q11 | Who is the supplier of the product Chai? | Exotic Liquids | ✓ | ✓ | ✓ | ✓ |
| q12 | How many products does the supplier Exotic Liquids supply? | 3 | ✓ | ✓ | ✗ 2 | ✗ 2 |
| q13 | How many orders did the customer Alfreds Futterkiste place? | 6 | ✓ | ✓ | ✓ | ✓ |
| q14 | How many orders did United Package ship? | 326 | ✓ | ✓ | ✗ 49 | ✗ 49 |
| q15 | What is the total freight charged by Federal Shipping? | $20,512.51 | ✓ | ✗ (no answer) | ✗ $2,711.75 | ✗ $1,209.61 |
| q16 | Which products are in the Seafood category? | Boston Crab Meat, Carnarvon Tigers, Escargots de Bourgogne, Gravad lax, Ikura, Inlagd Sill, Jack's New England Clam Chowder, Konbu, Nord-Ost Matjeshering, Rogede sild, Röd Kaviar, Spegesild | ✓ | ✗ Confections | ✗ (no answer) | ✗ Boston Crab Meat |
| q17 | How many customers are based in Germany? | 11 | ✓ | ✓ | ✗ 10 | ✓ |
| q18 | How many orders were placed in 1998? | 270 | ✓ | ✓ | ✗ 15 | ✗ 50 |
| q19 | What is the average order value? | $1,525.05 | ✓ | ✓ | ✗ $821.52 | ✗ $241.68 |
| q20 | How many products are discontinued? | 8 | ✓ | ✓ | ✗ 3 | ✗ 3 |

### Reading the result honestly

The baselines are not useless — TF-IDF gets 5/20 and embedding RAG
4/20, and all of those are simple single-hop lookups (who supplies
Chai, how many orders one customer placed, how many customers are in
Germany). Where both fail is aggregation: revenue, freight, and counts
over the whole dataset. Their top-50 retrieval only ever sees a
sample, so they undercount (Beverages revenue $14,499 TF-IDF /
$19,896 embedding vs the true $267,868; 49 of United Package's 326
orders; 50 of 1998's 270 orders) or answer from a sample (Janet
Leverling instead of Margaret Peacock for 1997). Dense retrieval does
not fix this: it scores slightly worse than TF-IDF here (4/20 vs
5/20), because the failure is retrieval scope, not retrieval quality
— on q16 it retrieved no chunks mentioning 'Seafood' at all and
returned no answer.

LLM mode (Qwen2.5-0.5B-Instruct) scores 18/20. The model routed 10
of the 20 questions itself and fell back to the rule-based parser for
the other 10. Its two misses show the failure modes honestly: on q15
the model produced a parse the handler could not answer ("I don't
know"), and on q16 it picked a valid but wrong intent
(`category_most_products` instead of `list_products_category`) and
answered "Confections" — then composed a confident wrong sentence,
"Confections are a product in the Seafood category." The 0.5B model
is the smallest usable size; a larger model would route better, and
the fallback is what keeps the score at 18 instead of lower. The
composed answers stated the scored value in 18 of 20 cases.

GraphRAG is 20/20 on this set, but that number needs its context:
the 20 questions were written to cover the intents the rule-based
parser supports (supplier/product/employee/customer/revenue/counts).
It is a closed question set, not open-ended QA — a question phrased
outside the covered intents returns "I don't know". The 100% says
the graph traversal is correct for these question shapes; it does
not say the system understands arbitrary business questions.

## Documents mode (Wikipedia)

Full write-up, including every LLM miss explained: [docs_mode.md](docs_mode.md).

### Corpus

60 Wikipedia country articles as plain-text extracts from the MediaWiki API, retrieved 2026-12-02 and committed in `data_docs/` (4.8 MB, with a `corpus.json` manifest). Text is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The committed copy is the exact text the eval ran on; `python fetch_corpus.py` re-downloads it, but articles change over time, so a fresh download may not reproduce the results.

### How it works

- **Ingestion** (`docs_ingest.py`): ~900-character sentence-aware chunks with overlap (7,225 chunks), rule-based entity extraction (capitalised names and years), and a `Document → CONTAINS → Chunk → MENTIONS → Entity` graph with 41,343 nodes and 123,870 edges.
- **Retrieval** (`docs_qa.py`): TF-IDF over chunks, then a graph rerank that prefers chunks from the article named in the question, chunks one entity-hop away, and the article's lead section.
- **Answering:** intent-specific regexes over the ranked chunks. The answer is the extracted value and the citation is the chunk it came from. No match means "I don't know" with no citation.
- **LLM modes** (`docs_llm.py`): the model reads the same top-3 passages and returns an answer plus a source. Its own answer is scored.

### Results

Scored two ways: the exact answer, and whether the cited passage actually contains it. Measured by `python run_docs_eval.py --llm`; full output in `results_docs.json`.

| Mode | Exact answer | Citation |
|---|---|---|
| Rule-based (TF-IDF + entity graph) | 20/20 | 20/20 |
| TF-IDF only (no graph rerank) | 6/20 | 6/20 |
| LLM Qwen2.5-0.5B-Instruct | 8/20 | 4/20 |
| LLM Qwen2.5-1.5B-Instruct | 17/20 | 18/20 |
| LLM SmolLM2-1.7B-Instruct | 16/20 | 19/20 |

The graph stage does the work: the same regexes over TF-IDF's top passage get 6/20. The 0.5B model mostly fails on format: it answers with the country name and rarely cites in a parseable form. The 1.5B and 1.7B models are a different class. Qwen2.5-1.5B's misses are one older population figure from the article and two right answers with an ISO code attached ("dinar (DZD)"), which the strict scorer counts as wrong. SmolLM2-1.7B's are genuine value errors: Brazil's former capital, two older population estimates, and "DZD" instead of "dinar".

## Papers mode

Question answering over 60 arXiv papers on retrieval-augmented
generation, knowledge-graph QA, and GraphRAG (5.1 MB, 7,135 chunks,
29,863 graph nodes, 157,990 edges, 393 citation edges, 125 reported
results). Corpus: `data_papers/` + `data_papers/corpus_papers.json`,
reproduced with `python fetch_corpus_papers.py`. Full write-up:
`docs_papers.md`.

The 20 questions are tough and indirect - no question asks directly
for a fact stated in one place. Each one forces reasoning across the
graph: identify a paper from a description, follow a citation chain,
compare two reported numbers and subtract, exclude a dataset, pick
the best reported score, count or list the papers that cite one.

| Mode | Exact | Citation |
| --- | --- | --- |
| Rule-based (graph reasoning) | 20/20 = 100% | 20/20 = 100% |
| TF-IDF only (no graph) | 5/20 = 25% | 5/20 = 25% |
| LLM Qwen2.5-0.5B-Instruct | 1/20 = 5% | 3/20 = 15% |
| LLM Qwen2.5-1.5B-Instruct | 2/20 = 10% | 13/20 = 65% |
| LLM SmolLM2-1.7B-Instruct | 2/20 = 10% | 8/20 = 40% |

![Papers accuracy comparison](results_papers/accuracy_comparison.svg)
![Papers per-question correctness](results_papers/per_question_correctness.svg)

No LLM gets any comparison, best-pick, exclusion, or cites-who
question right: the failures are in the reasoning step (arithmetic,
set operations, counting), not in finding the evidence. Per-question
results and charts: `results_papers/report.html`.

## How to run the evals

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On a CPU-only machine, install torch from the CPU index first
(the default wheel is CUDA and much larger):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Tables mode:

```bash
python run_eval.py                      # fast path: rule-based + TF-IDF only
python run_eval.py --embedding          # + dense embedding baseline
python run_eval.py --llm --embedding    # + LLM mode; the reported numbers
python make_visuals.py                  # regenerate the SVG charts + HTML report in results/
python verify_results.py                # re-runs the fast path + embedding, checks results.json + README + visuals
python verify_results.py --llm          # also re-runs the LLM mode
```

Documents mode:

```bash
python run_docs_eval.py                 # fast path: rule-based + TF-IDF only
python run_docs_eval.py --llm           # + the three LLM modes; the reported numbers
python run_docs_eval.py --llm-only 1.5b # one model only (0.5b, 1.5b, smollm2)
```

Tests:

```bash
python -m pytest tests/ -q              # unit + website tests (mocked models); integration tests need cached models
```

`--llm` in tables mode downloads Qwen2.5-0.5B-Instruct (~1GB, once) into the
Hugging Face cache; `--embedding` downloads all-MiniLM-L6-v2
(~90MB, once). Documents-mode `--llm` downloads the 0.5B model (~1 GB) and the 1.5B and 1.7B models (~3 GB each). Nothing is stored in the repo. LLM modes take several
minutes on CPU. Enable tables LLM mode with
`GRAPHRAG_USE_LLM=1` in code, or `--llm` on the command line.

Try a single question:

```bash
python -c "
import sys; sys.path.insert(0, 'src')
from graphrag_enterprise_qa.graph_build import build_graph
from graphrag_enterprise_qa.qa import answer_question
g, idx = build_graph()
print(answer_question('Which employee handled the most orders in 1997?', g, idx)[0])
"
```

## Honest limits

- **In-memory NetworkX only.** There is no Neo4j server, no
  persistent graph store, no vector database and no Cypher. Both graphs are rebuilt
  on every start. They fit these datasets (1,047 and 41,343 nodes); they
  would not fit a production ERP database or document store.
- **Closed question sets.** Tables mode covers the intents its parser
  supports; documents mode covers six fact types (capital, largest city,
  population, language, currency, area). Anything else returns
  "I don't know". The 20/20 scores say the pipelines are correct for these
  question shapes, not that they understand arbitrary questions.
- **Rule-based parsing and extraction by default, small LLMs in LLM modes.** Intent
  comes from keyword rules and entity names matched against the
  graph. Documents-mode entity extraction is capitalised names and years only,
  so it misses paraphrase and coreference. The LLMs are 0.5B–1.7B models on CPU
  and can mis-route or mis-extract; the evals report how often.
- **The tables LLM composes, it does not compute.** In tables LLM mode the model
  writes the final sentence, but the scored value always comes from
  graph traversal. The eval reports how many composed sentences
  actually state the value.
- **Small data.** Northwind has 830 orders and 77 products; the document corpus is
  60 articles. Nothing about scale, latency at production size, or real ERP
  data quality is demonstrated.
- **Retrieval baselines are simple by design.** Top-50 TF-IDF and
  top-50 dense embeddings over flattened rows; a stronger baseline
  (larger k, hybrid retrieval, SQL generation) would score higher.
  The comparison shows the graph's advantage on aggregation and reranking, not a
  ceiling for retrieval.

## Project layout

```
graphrag-enterprise-qa/
├── README.md
├── docs_mode.md           # documents mode: design, results, every LLM miss explained
├── requirements.txt       # eval dependencies (includes torch + transformers for LLM modes)
├── Dockerfile             # the website image (rule-based modes, no model downloads)
├── run_eval.py            # tables eval -> results.json [--llm] [--embedding]
├── run_docs_eval.py       # documents eval -> results_docs.json [--llm] [--llm-only ...]
├── verify_results.py      # re-run the tables eval, check results.json + README + visuals [--llm]
├── make_visuals.py        # regenerate results/*.svg + results/report.html from results.json
├── fetch_corpus.py        # re-download the Wikipedia corpus into data_docs/
├── merge_docs_results.py  # merge per-model documents results into results_docs.json
├── results.json           # tables results (run_eval.py --llm --embedding)
├── results_docs*.json     # documents results (merged + per model)
├── results/               # accuracy_comparison.svg, per_question_correctness.svg, report.html
├── data/                  # Northwind CSVs (8 tables, 220 KB)
├── data_docs/             # 60 Wikipedia articles + corpus.json (4.8 MB, CC BY-SA 4.0)
├── app/                   # FastAPI website: main.py, graph_view.py, templates/, static/
├── src/graphrag_enterprise_qa/
│   ├── data.py            # CSV loading + name indexes
│   ├── graph_build.py     # CSVs -> NetworkX MultiDiGraph
│   ├── qa.py              # tables GraphRAG: parse + traverse + answer (rule-based)
│   ├── llm.py             # tables LLM mode: Qwen2.5-0.5B-Instruct routing + composing
│   ├── baseline.py        # TF-IDF retrieval baseline
│   ├── embedding_baseline.py  # dense embedding retrieval baseline
│   ├── eval.py            # pandas ground truth + scoring
│   ├── questions.json     # the 20 tables questions
│   ├── docs_ingest.py     # documents: chunking, entity extraction, graph, TF-IDF
│   ├── docs_qa.py         # documents: two-stage retrieval + extraction + citation
│   ├── docs_llm.py        # documents LLM modes
│   ├── docs_eval.py       # documents scoring (exact + citation)
│   └── questions_docs.json  # the 20 documents questions
└── tests/                 # pytest tests (mocked models; integration tests need cached models)
```
