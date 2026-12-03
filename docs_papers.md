# Papers mode (papers mode)

GraphRAG question answering over AI research papers from arXiv,
alongside the existing CSV mode (Northwind tables) and documents mode
(Wikipedia country articles). Same honest style: verified numbers
only, limits stated plainly.

The documents mode's 20 questions were weak single-fact lead
lookups ("What is the capital of France?"). Papers mode was built
because the questions had to be tough and indirect: every question
forces reasoning across the graph, and no question directly asks for
a fact stated in one place.

## Corpus

- **Source:** 60 arXiv papers on retrieval-augmented generation,
  knowledge-graph QA, and GraphRAG. Metadata via the arXiv API;
  full text via ar5iv HTML (`ar5iv.labs.arxiv.org/html/<id>`), which
  gives clean sectioned text. No paper needed the PDF fallback.
  Retrieved 2026-12-02. Reproduced with one command:
  `python fetch_corpus_papers.py`.
- **Files:** `data_papers/` (one `.txt` per paper, filename = arXiv
  ID) + `data_papers/corpus_papers.json` (manifest: arXiv ID, title,
  authors, year, categories, license, byte size, sections).
- **Size:** 60 papers, 5,055,856 bytes (~5.1 MB), 5,004,628
  characters, 6,793 references. 7,135 chunks, 29,863 graph nodes,
  157,990 edges.
- **Years:** 2020: 4, 2022: 2, 2023: 24, 2024: 22, 2025: 8. Six
  2020-2022 foundations are included deliberately so lineage
  questions have their cited foundations in-corpus (RAG, DPR, FiD,
  REALM, HyDE, ATLAS).
- **Licenses:** 34 arXiv non-exclusive-distrib 1.0, 17 CC BY 4.0,
  3 CC BY-NC-SA 4.0, 3 CC BY-NC-ND 4.0, 2 CC BY-SA 4.0, 1 CC0 1.0.
  Only papers whose licence permits redistribution with attribution
  are kept; nothing restrictive was included. No paper was dropped
  for fetch or licence reasons (0 drops).
- **Note on scale:** 60 papers is a real corpus, not a toy, but it
  is NOT a large corpus. Nothing here measures large-corpus
  behaviour (indexing time at scale, retrieval latency over millions
  of chunks, extraction cost). See "Honest limits".

### Paper list (60)

| Year | arXiv ID | Title |
| --- | --- | --- |
| 2020 | 2004.04906 | Dense Passage Retrieval for Open-Domain Question Answering |
| 2020 | 2007.01282 | Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering |
| 2020 | 2002.08909 | REALM: Retrieval-Augmented Language Model Pre-Training |
| 2020 | 2005.11401 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks |
| 2022 | 2208.03299 | Atlas: Few-shot Learning with Retrieval Augmented Language Models |
| 2022 | 2212.10496 | Precise Zero-Shot Dense Retrieval without Relevance Labels |
| 2023 | 2311.09476 | ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems |
| 2023 | 2305.06983 | Active Retrieval Augmented Generation |
| 2023 | 2309.01431 | Benchmarking Large Language Models in Retrieval-Augmented Generation |
| 2023 | 2312.08976 | Dynamic Retrieval-Augmented Generation |
| 2023 | 2311.04177 | Enhancing LLM Intelligence with ARM-RAG: Auxiliary Rationale Memory for Retrieval Augmented Generation |
| 2023 | 2310.20158 | GAR-meets-RAG Paradigm for Zero-Shot Information Retrieval |
| 2023 | 2308.09687 | Graph of Thoughts: Solving Elaborate Problems with Large Language Models |
| 2023 | 2312.06185 | KnowGPT: Knowledge Graph based Prompting for Large Language Models |
| 2023 | 2308.11730 | Knowledge Graph Prompting for Multi-Document Question Answering |
| 2023 | 2306.04136 | Knowledge-Augmented Language Model Prompting for Zero-Shot Knowledge Graph Question Answering |
| 2023 | 2311.08377 | Learning to Filter Context for Retrieval-Augmented Generation |
| 2023 | 2305.02437 | Lift Yourself Up: Retrieval-augmented Text Generation with Self Memory |
| 2023 | 2308.09729 | MindMap: Knowledge Graph Prompting Sparks Graph of Thoughts in Large Language Models |
| 2023 | 2310.15484 | NuTrea: Neural Tree Search for Context-guided Multi-hop KGQA |
| 2023 | 2312.07559 | PaperQA: Retrieval-Augmented Generative Agent for Scientific Research |
| 2023 | 2309.15217 | Ragas: Automated Evaluation of Retrieval Augmented Generation |
| 2023 | 2310.01061 | Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning |
| 2023 | 2312.10997 | Retrieval-Augmented Generation for Large Language Models: A Survey |
| 2023 | 2309.11206 | Retrieve-Rewrite-Answer: A KG-to-Text Enhanced LLMs Framework for Knowledge Graph Question Answering |
| 2023 | 2310.11511 | Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection |
| 2023 | 2305.09645 | StructGPT: A General Framework for Large Language Model to Reason over Structured Data |
| 2023 | 2307.07697 | Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph |
| 2023 | 2306.04009 | Triggering Multi-Hop Reasoning for Question Answering in Language Models using Soft Prompts and Random Walks |
| 2023 | 2306.08302 | Unifying Large Language Models and Knowledge Graphs: A Roadmap |
| 2024 | 2412.17031 | A Reality Check on Context Utilisation for Retrieval-Augmented Generation |
| 2024 | 2401.15884 | Corrective Retrieval Augmented Generation |
| 2024 | 2412.18644 | DynaGRAG \| Exploring the Topology of Information for Advancing Language Understanding and Generation in Graph Retrieval-Augmented Generation |
| 2024 | 2404.16130 | From Local to Global: A Graph RAG Approach to Query-Focused Summarization |
| 2024 | 2402.07630 | G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering |
| 2024 | 2412.18431 | GeAR: Graph-enhanced Agent for Retrieval-augmented Generation |
| 2024 | 2408.08921 | Graph Retrieval-Augmented Generation: A Survey |
| 2024 | 2405.14831 | HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models |
| 2024 | 2408.04948 | HybridRAG: Integrating Knowledge Graphs and Vector Retrieval Augmented Generation for Efficient Information Extraction |
| 2024 | 2409.13731 | KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation |
| 2024 | 2412.05547 | KG-Retriever: Efficient Knowledge Indexing for Retrieval-Augmented Large Language Models |
| 2024 | 2411.05844 | LEGO-GraphRAG: Modularizing Graph-based Retrieval-Augmented Generation for Design Space Exploration |
| 2024 | 2410.05779 | LightRAG: Simple and Fast Retrieval-Augmented Generation |
| 2024 | 2412.17032 | MINTQA: A Multi-Hop Question Answering Benchmark for Evaluating LLMs on New and Tail Knowledge |
| 2024 | 2409.05591 | MemoRAG: Boosting Long Context Processing with Global Memory-Enhanced Retrieval Augmentation |
| 2024 | 2407.12216 | Mindful-RAG: A Study of Points of Failure in Retrieval Augmented Generation |
| 2024 | 2401.18059 | RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval |
| 2024 | 2501.00309 | Retrieval-Augmented Generation with Graphs (GraphRAG) |
| 2024 | 2410.22353 | RuleRAG: Rule-Guided Retrieval-Augmented Generation with Language Models for Question Answering |
| 2024 | 2412.15272 | SimGRAG: Leveraging Similar Subgraphs for Knowledge Graphs Driven Retrieval-Augmented Generation |
| 2024 | 2406.11460 | TRACE the Evidence: Constructing Knowledge-Grounded Reasoning Chains for Retrieval-Augmented Generation |
| 2024 | 2407.10805 | Think-on-Graph 2.0: Deep and Faithful Large Language Model Reasoning with Knowledge-guided Retrieval Augmented Generation |
| 2025 | 2501.13958 | A Survey of Graph Retrieval-Augmented Generation for Customized Large Language Models |
| 2025 | 2501.14300 | Fast Think-on-Graph: Wider, Deeper and Faster Reasoning of Large Language Model on Knowledge Graph |
| 2025 | 2502.01113 | GFM-RAG: Graph Foundation Model for Retrieval Augmented Generation |
| 2025 | 2506.02404 | GraphRAG-Bench: Challenging Domain-Specific Reasoning for Evaluating Graph Retrieval-Augmented Generation |
| 2025 | 2501.15378 | How to Mitigate Information Loss in Knowledge Graphs for GraphRAG: Leveraging Triple Context Restoration and Query-Driven Feedback |
| 2025 | 2502.11371 | RAG vs. GraphRAG: A Systematic Evaluation and Key Insights |
| 2025 | 2503.06474 | ROGRAG: A Robustly Optimized GraphRAG Framework |
| 2025 | 2509.21710 | Think-on-Graph 3.0: Efficient and Adaptive LLM Reasoning on Heterogeneous Graphs via Multi-Agent Dual-Evolving Context Retrieval |

## How it works

- **Ingestion** (`src/graphrag_enterprise_qa/papers_ingest.py`):
  section-aware chunking on headings (Abstract, Introduction,
  Method, Experiments, Results, Conclusion), ~900-character
  sentence-aware chunks with ~120 characters of overlap, never
  crossing a section boundary. The reference list is chunked too, as
  a References section: without it, no chunk ever contains a cited
  paper's title, so a citation for "which paper cites X" has nowhere
  to point. Entities are extracted with rules: methods/models,
  datasets (gazetteer with word-boundary matching and canonical
  aliases, e.g. NQ = Natural Questions, 2WikiMQA =
  2WikiMultihopQA, WebQuestionsSP = WebQSP), metrics, dates, and
  names. A NetworkX `MultiDiGraph` is built with
  `Paper --CONTAINS--> Chunk --MENTIONS--> Entity` edges plus
  `Paper --CITES--> Paper` (reference titles matched against corpus
  titles, exact normalized title + arXiv ID + token-set overlap
  >= 0.8), `Paper --USES_METHOD--> Method`,
  `Paper --EVALUATES_ON--> Dataset`, and
  `Paper --REPORTS--> Result` (metric + value).
- **"Evaluated on" means named in the paper's own results sections**
  (abstract, experiments, results, evaluation, conclusion), not
  merely mentioned anywhere. A dataset named only in the references
  (e.g. HotpotQA, cited by the GraphRAG paper's bibliography) is
  not an evaluation dataset. GraphRAG itself therefore has no
  evaluation datasets in the graph: it does query-focused
  summarization, not QA benchmarking.
- **Result extraction:** two sources. Absolute table triples from
  results tables whose header maps datasets to metrics (one-to-one
  or uniform multi-metric; multi-level headers with uneven spans
  are skipped). Margin triples from prose sentences of the form
  "<method> outperformed <baseline> by N% <metric> on <dataset>",
  with a pronoun fallback ("outperformed it" resolves to the method
  named earlier in the sentence) and the subject taken from the
  method named just before the verb, so "Self-CRAG outperformed
  Self-RAG by 20.0%" is attributed to Self-CRAG, not CRAG.
  125 result triples in total (123 absolute + 2 margin... see the
  counts below).
- **Answering** (rule-based, `papers_qa.py`): six intents, each
  computed from the graph, not from text search:
  - `identify_paper` - the paper whose method the description fits
    (cites a method, reports a value, evaluates on a dataset, or
    cites a set of papers in a year).
  - `lineage` - two-hop citation chains: the paper a method builds
    on (by year + title words), or the dataset one paper evaluated
    on that another did not.
  - `compare_numbers` - two reported values on the same
    (dataset, metric), optionally under one base-model block, with
    the difference computed; or the difference between two reported
    margins.
  - `exclusion` - the method whose evaluation-dataset set contains
    some datasets and not another.
  - `best_pick` - the method with the highest reported value on one
    (dataset, metric), optionally under one base-model block.
  - `cites_who` - how many papers cite one paper, or which papers
    in a year cite it.
  Every answer cites the chunk the facts came from (a table chunk
  for numbers, a References chunk for a citation, a results-section
  chunk for a dataset). "I don't know" when the facts are not found.
- **TF-IDF baseline** (`papers_qa.py`): the top-10 TF-IDF chunks,
  tables parsed out of them. It may answer only the numeric
  questions, by parsing a table out of retrieved chunks. Multi-hop
  questions cannot be answered from retrieved chunks, so the
  baseline says "I don't know" for them. That is the point of the
  baseline: it shows what plain retrieval can and cannot do.
- **LLM modes** (`papers_llm.py`): the model reads the question
  plus the evidence chunks the rule-based mode gathers for that
  question (per paper / per fact, up to 8 chunks) and returns a
  short answer plus "Source: [n]". The model's own answer is
  scored: for papers, pulling the value out of the evidence AND
  doing the reasoning (comparing two numbers, listing every citing
  paper) IS the task. All models run on CPU in bfloat16 with greedy
  decoding, max 160 new tokens (a 5-title list needs more than the
  docs mode's 64).

## Evaluation

- **Questions:** 20 in
  `src/graphrag_enterprise_qa/questions_papers.json` (4
  identify-the-paper, 4 two-hop lineage, 5 numeric comparisons with
  arithmetic, 3 exclusion, 2 best-pick, 2 cites-who). Every
  ground-truth answer was verified verbatim in the corpus text
  before the eval ran, and every question was checked to have
  exactly one answer in the graph. Numbers compare with 5%
  tolerance. The questions carry slots (method, dataset, metric,
  paper, year) in the same style as questions_docs.json carries
  "country": the slots name the entities the question is about, and
  the rule-based solver reasons over the graph from them. The LLM
  modes get only the question text.
- **Scoring:** exact answer match AND citation accuracy. The
  citation check is kind-aware: a paper-title answer is cited when
  the cited chunk holds the title or comes from that paper; a
  method answer when the chunk comes from the paper that introduced
  it; a comparison when the cited chunk holds both compared values;
  a computed difference when the chunk holds both source margins; a
  count when the chunk names the method being counted; a list when
  the chunk holds one of the listed titles or names the cited
  method. A right answer with a wrong citation scores exact=1,
  citation=0.
- **Runner:** `python run_papers_eval.py [--llm] [--llm-only ...]`.
  Results: `results_papers.json`. The three LLM runs are done one
  model at a time (`--llm-only qwen-0.5b`, then `qwen-1.5b`, then
  `smollm2-1.7b`, each to its own `results_papers_<model>.json`)
  and merged with `python merge_papers_results.py`, because a
  combined three-model run was killed by a runtime restart before
  writing anything. The merge verifies the fast-path rows are
  identical across runs and recomputes every total from the rows.

## Results (20 questions)

| Mode | Exact | Citation |
| --- | --- | --- |
| Rule-based (graph reasoning) | 20/20 = 100% | 20/20 = 100% |
| TF-IDF only (no graph) | 5/20 = 25% | 5/20 = 25% |
| LLM Qwen2.5-0.5B-Instruct | 1/20 = 5% | 3/20 = 15% |
| LLM Qwen2.5-1.5B-Instruct | 2/20 = 10% | 13/20 = 65% |
| LLM SmolLM2-1.7B-Instruct | 2/20 = 10% | 8/20 = 40% |

## Reading the result honestly

- **The rule-based 20/20 is on a closed question set.** The 20
  questions cover the six intents the solver supports, and every
  answer is derivable from the extracted graph. It says the
  extraction + reasoning pipeline is correct for these question
  shapes; it does not say the system understands arbitrary paper
  questions. A question outside the six intents returns
  "I don't know".
- **The graph stage does the work.** TF-IDF with table parsing gets
  5/20: the single-table comparisons where the question names the
  paper, dataset, and metric outright. Everything that needs a
  citation edge, a dataset set, or a second hop gets "I don't know".
  The gap is reasoning over the graph, not retrieval.
- **No LLM gets any comparison, best-pick, exclusion, or cites-who
  question right (0/15 on comparisons, 0/6 on best-pick, 0/9 on
  exclusion, 0/6 on cites-who).** All five LLM exact hits across
  the three models are title lookups (identify/lineage). The
  failures are in the reasoning step, not in finding the evidence:
  Qwen2.5-1.5B cites the right chunk on 13/20 questions but still
  scores 2/20 exact.
- **Arithmetic defeats all three models.** On the four table
  comparisons, the models get the right winner but the wrong
  difference (Qwen 1.5B: p10 "Self-CRAG by 0.7 points" instead of
  2.0, p12 "by 0.7 points" instead of 1.0, p13 "by 0.3 points"
  instead of 12.9 - it compared the wrong columns), or the wrong
  winner and the wrong difference (Qwen 0.5B: p09 "Self-CRAG by 1
  point" instead of "CRAG by 5.9 points"; SmolLM2: p12/p13
  "IRCoT + HippoRAG (Contriever) by 5 points" - the wrong
  retriever variant and the wrong difference). For the margin
  difference (p11), all three return one of the margins instead of
  subtracting (0.5B: "20.0 points"; 1.5B: "20.0%"; SmolLM2: "20.0%
  points"). SmolLM2 gives the same wrong answer to both block
  questions (p09/p10: "Self-CRAG by 1.1 points" twice - it did not
  distinguish the two base-model blocks).
- **Set operations defeat all three models.** For the exclusion
  questions, the models list the datasets instead of the method
  (SmolLM2 p16: "PopQA, Biography, PubHealth, and Arc-Challenge"),
  list both datasets instead of the difference (Qwen 1.5B p08:
  "StructGPT evaluated on WebQSP and MetaQA"), or answer with the
  paper title instead of the method name (Qwen 1.5B p14/p15 give
  the full Self-RAG / NuTrea titles; the strict scorer counts
  those wrong). For the cites-who list (p20), Qwen 1.5B lists
  author names ("Asai et al.; Bai et al.; ...") instead of paper
  titles, and SmolLM2 lists four titles including "Self-RAG"
  itself - the cited paper, not a citing paper - while missing
  KG-Retriever and Think-on-Graph 2.0.
- **Counting is guessing, not counting.** For "how many papers cite
  GraphRAG" (p19, answer 20), Qwen 0.5B answers "Points", Qwen
  1.5B answers "1 point", SmolLM2 answers "3 points". Each model
  sees only the citing papers in its evidence (up to 3 chunks) and
  reports a number near what it saw instead of counting the graph.
  A count question is only answerable from the graph, not from
  retrieved passages.
- **The 0.5B model also fails on format.** It echoes the method
  name instead of the answer (p20: "Self-rag" eight times), appends
  chunk ids to answers (p02: "..., chunk 2401.15884#37"), drops
  part of a method name (p12: "HippoRAG (ColBERTv2)" without
  "IRCoT +"), and hallucinates (Qwen 1.5B p01: "Proposition
  (ColBERTv2)", a method name that appears nowhere in the
  evidence). Its one exact hit (p05, RAPTOR) has a bad citation.
- **The 1.5B model's citations are the best of the LLMs (13/20)**
  because it usually points at the chunk holding the right facts,
  even when its composed answer is wrong. Its two exact hits are
  the two lineage questions whose answer is a single unambiguous
  title in the evidence (p05 RAPTOR, p06 GraphRAG).

## Honest limits

- **Small corpus.** 60 papers is a real corpus, not large-corpus
  scale. Nothing here measures indexing or retrieval at scale.
- **Rule-based extraction bounds the graph.** Methods, datasets,
  and results come from gazetteers, table parsing, and regexes over
  ar5iv HTML. Anything the gazetteer does not name (e.g. a dataset
  spelled a new way) is invisible to the graph, and a paper whose
  results live in prose or in a figure is not captured.
- **Only two papers' tables parse.** CRAG and HippoRAG have
  tables whose headers map datasets to metrics uniformly; every
  other results table in the corpus has multi-level headers with
  uneven spans (e.g. Self-RAG's table: 7 datasets, 10 metrics)
  that cannot be recovered from the flattened text, so they are
  skipped. Numeric comparisons are therefore within-paper, not
  cross-paper. The CRAG table's Self-RAG*/Self-CRAG PubHealth
  values (0.7/0.6) look anomalous (likely a paper typo or rendering
  artifact) and are never used in a question.
- **Citation matching is title-based and misses paraphrases.** A
  reference is matched to a corpus paper by normalized title, arXiv
  ID, or token-set overlap >= 0.8. A reference that paraphrases a
  title, or cites a paper by a short name only, is missed. 393
  CITES edges were found; the true citation count inside the corpus
  is higher.
- **"Evaluated on" is a section heuristic.** A dataset counts as
  evaluated-on when named in the paper's results sections. A paper
  that names its evaluation datasets only in an appendix or a table
  caption can be missed, and a survey that discusses a dataset in
  its results section can be counted as evaluating on it. Dataset
  sets were spot-checked by hand for the papers the questions use
  (CRAG, Self-RAG, HippoRAG, G-Retriever, StructGPT, NuTrea,
  MemoRAG, KG Prompting), including catching that MemoRAG evaluates
  on 2WikiMultihopQA under the spelling "2WikiMQA" and that
  G-Retriever evaluates on ExplaGraphs and SceneGraphs as well as
  WebQSP.
- **LLM answers come from retrieved evidence, not the graph.** The
  LLM modes read up to 8 evidence chunks and compose the answer
  themselves. They can misread a table, drop a title from a list,
  or guess a count instead of counting. Their misses are reported
  per question in `results_papers/report.html`.
- **The 7.0% vs 20.0% margins (question p11) are under different
  base models.** CRAG beats RAG by 7.0% accuracy on PopQA under
  SelfRAG-LLaMA2-7b; Self-CRAG beats Self-RAG by 20.0% under
  LLaMA2-hf-7b. The question asks for the difference between the
  two headline margins the paper reports (13.0 points), not a
  same-base-model comparison.
- **Llama-3.2-1B-Instruct is absent for an access reason, not a
  performance reason:** its repo is gated (HTTP 401 without an
  accepted Meta licence), so it could not be downloaded.
- **Counts:** 125 result triples (123 absolute table triples + 2
  margin triples). 393 CITES edges. 60 Paper nodes, 7,135 Chunk
  nodes, 29,863 nodes and 157,990 edges in total.
