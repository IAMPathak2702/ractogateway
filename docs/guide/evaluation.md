# Evaluation

`ractogateway.evaluation` measures every layer of an LLM application: ingestion,
retrieval, RAG generation, agents, and general LLM output. All five families share
one core:

```bash
pip install "ractogateway[evaluation]"   # optional: rapidfuzz, pyyaml, numpy
```

```python
from ractogateway.evaluation import (
    GoldenDataset, evaluate, aevaluate,          # core
    rag_evaluation, retrieval_evaluation,        # families (lazy-loaded)
    ingestion_evaluation, agent_evaluation, llm_evaluation,
)
```

## Golden datasets: any file, any string

`GoldenDataset.load(source)` accepts:

| Source | Example |
|---|---|
| File path | `.json`, `.jsonl`, `.ndjson`, `.csv`, `.tsv`, `.yaml`, `.xlsx`, `.parquet`, `.md` (table), `.txt` |
| BEIR folder | `queries.jsonl` + `qrels/test.tsv` (+ `corpus.jsonl`) |
| Raw string | JSON, JSONL, CSV, a Markdown table, `Q: … / A: …` pairs, or one question per line |
| Python objects | `list[dict]`, `{"samples": [...]}`, column dicts, pandas / polars DataFrames, HF `datasets.Dataset` |

Field names from Ragas (0.1 and 0.2+), DeepEval, TruLens, LangSmith, MLflow,
Phoenix and promptfoo are mapped onto one canonical {class}`GoldenSample`:

| Canonical field | Also accepted as |
|---|---|
| `user_input` | question, query, input, prompt, instruction, goal |
| `response` | answer, output, actual_output, prediction, completion |
| `reference` | ground_truth, expected_output, expected_answer, target, ideal |
| `retrieved_contexts` | contexts, retrieval_context, documents, passages (strings or `{id, text}` dicts) |
| `reference_contexts` | gold_contexts, relevant_contexts, evidence |
| `retrieved_context_ids` / `reference_context_ids` | doc_ids / relevant_ids, gold_ids, qrels |
| `relevance` | graded relevance `{doc_id: grade}` |
| `tool_calls` / `reference_tool_calls` | trajectory, expected_tool_calls |
| `conversation` | messages, turns, chat_history |

Map anything else with `field_map={"my_col": "reference"}`. Unknown columns are kept
as extra fields.

```python
ds = GoldenDataset.load("golden.csv")
ds = GoldenDataset.load('[{"question": "Capital of France?", "ground_truth": "Paris"}]')
ds = GoldenDataset.load("Q: What is RAG?\nA: Retrieval-augmented generation")
```

## Running an evaluation

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.evaluation import evaluate, rag_evaluation as rag

judge = gpt.Chat(model="gpt-4o-mini")        # any kit, or a callable prompt -> str
report = evaluate("golden.jsonl", rag.rag_metrics(llm=judge, embedder=my_embedder))

print(report.to_markdown())                  # mean, 95% bootstrap CI, pass rate (Wilson CI)
report.to_csv("scores.csv"); report.to_json("scores.json"); report.to_html("scores.html")
report.failures("faithfulness")              # samples below threshold or with errors
report.compare(new_report)                   # paired bootstrap delta + McNemar p-value
```

* Scores are in `[0, 1]`. **`None` means undefined** (for example, faithfulness of a
  response with zero claims). Undefined scores are excluded from aggregates, never
  counted as 0.
* A metric that fails (judge down, malformed output) records `error` on its result,
  and the run continues. Pass `raise_exceptions=True` to fail fast.
* `aevaluate(..., max_concurrency=8)` is the async version. Every metric has
  `score` / `ascore`.
* The judge runs at temperature 0, must answer with JSON, and retries on malformed
  output. `LLMJudge` tracks calls and tokens.

## RAG evaluation

`from ractogateway.evaluation import rag_evaluation as rag`

| Metric | Measures | Needs |
|---|---|---|
| `Faithfulness` | response claims supported by the contexts / all claims | llm |
| `AnswerRelevancy` | mean cosine(question, questions regenerated from the response), zeroed if noncommittal | llm + embedder |
| `ContextPrecision` / `ContextPrecisionWithoutReference` | Σ P@k·vₖ / Σ vₖ: are relevant chunks ranked first? | llm |
| `ContextRecall` | reference claims attributable to the contexts | llm |
| `ContextEntityRecall` | reference entities present in the contexts | llm |
| `ContextRelevance` | fraction of the contexts relevant to the question | llm |
| `Groundedness` | TruLens: each sentence scored 0–3 for evidence, then normalised | llm |
| `NoiseSensitivity` | incorrect claims induced by relevant / irrelevant chunks | llm |
| `FactualCorrectness` | claim-level precision / recall / F1 against the reference | llm |
| `AnswerCorrectness` | weighted factual F1 + semantic similarity | llm + embedder |
| `CitationAccuracy` | `[1]` / `[doc_id]` citations support their sentences (precision + recall) | llm |
| `HallucinationRate`, `Completeness` | unsupported claims; reference points covered | llm |
| `RAGCheckerEvaluator` | builds **one** claim×text entailment matrix and derives all 11 RAGChecker metrics | llm |
| `ConversationalFaithfulness` / `ConversationalRelevancy` | multi-turn variants over `conversation` | llm |
| `ExactMatch`, `TokenF1`, `StringPresence`, `ContainsReference` | SQuAD-normalised string metrics | — |
| `SemanticSimilarity` | embedding cosine between response and reference | embedder |
| `LexicalFaithfulness`, `NonLLMContextPrecision`, `NonLLMContextRecall` | deterministic overlap proxies | — |

Presets: `rag.rag_metrics(llm, embedder, preset="core" | "full" | "non_llm")`.

```python
checker = rag.RAGCheckerEvaluator(llm=judge)
report = evaluate(ds, checker.metrics())     # ragchecker_precision, ..._recall, ..._f1, ...
```

## Retrieval evaluation

`from ractogateway.evaluation import retrieval_evaluation as retrieval`

Deterministic metrics over ids, with graded relevance: `HitRate`, `RecallAtK`,
`PrecisionAtK`, `F1AtK`, `MRR`, `MAP`, `NDCG` (linear gain by default, as in
BEIR / pytrec_eval; `gain="exponential"` optional) and `RPrecision`. When a golden
set has texts but no ids, retrieved chunks are matched to gold contexts by text
(`match_mode="auto" | "exact" | "contains" | "token" | "fuzzy"`), and each gold item
is matched at most once. `LLMContextRelevance` uses a judge when there is no gold
data at all.

`RetrieverEvaluator` **runs** your retriever and scores it at several cutoffs:

```python
from ractogateway import ractosearch as rs

evaluator = retrieval.RetrieverEvaluator(index, ks=(1, 3, 5, 10))   # SearchIndex, RactoRAG, or fn(query, k)
report = evaluator.run("golden_qrels.jsonl")                       # recall@5, ndcg@10, ... + latency p50/p95

cmp = retrieval.compare_retrievers(
    {"bm25": keyword_index, "hybrid": hybrid_index}, "golden.jsonl", baseline="bm25"
)
```

## Ingestion evaluation

`from ractogateway.evaluation import ingestion_evaluation as ingestion`

Most RAG failures start before retrieval: text lost in parsing, mojibake, chunks
cut mid-sentence, wrong offsets, duplicate chunks, broken embeddings.
`IngestionEvaluator` checks each layer and returns concrete issues. Each issue has a
severity, a code, a location (doc / chunk / page / char offsets) and a suggested fix.

```python
ev = ingestion.IngestionEvaluator(embedder=my_embedder)       # every option is optional
report = ev.run(documents=docs, chunks=chunks, embeddings=vectors, sources=raw_texts)

print(report.health_score, report.passed)
print(report.to_markdown())
for issue in report.filter_issues(severity="error"):
    print(issue.code, issue.location, issue.suggested_fix)

# Run a RactoRAG's own reader + chunker on real files, without writing to the vector store
report = ingestion.evaluate_rag_ingestion(rag, files=["./docs"])
```

| Layer | Checks |
|---|---|
| Parsing / OCR | empty content, text coverage against the source, encoding and mojibake (`Ã©`, `â€™`, U+FFFD, NUL), hyphenation and line-break artefacts, repeated headers and footers, lost tables and headings, OCR confidence, gibberish (script-aware, so Hindi, Thai and CJK are not flagged), language consistency, duplicate documents |
| Chunking | size bounds and distribution, mid-sentence and mid-word boundaries, actual vs configured overlap, offset integrity (`content == doc[start:end]`), coverage gaps, exact and near-duplicate chunks (MinHash / SimHash), orphan chunks, metadata completeness, index consistency, boilerplate leakage, PII and secrets (always masked), token IoU / precision / recall against gold evidence spans |
| Embeddings | NaN / inf, zero norm, dimension mismatch, duplicate vectors for different texts, anisotropy and collapse (mean cosine, effective rank), norm outliers, re-embedding consistency |
| End-to-end | chunk **self-retrievability**: a question is generated from each sampled chunk and must retrieve that chunk (hit@k, MRR, nDCG). The default retriever is an in-memory RactoSearch index. |

`SyntheticTestsetGenerator(llm).generate(documents, testset_size=50)` builds a
`GoldenDataset`. The default mix is single-hop specific 50%, multi-hop abstract 25%
and multi-hop specific 25%. Every sample carries `reference_contexts` and
`reference_context_ids`, so you can evaluate retrieval directly. Without an LLM it
falls back to deterministic extractive Q/A.

## Agent evaluation

`from ractogateway.evaluation import agent_evaluation as agent`

`Trajectory.coerce(...)` normalises ractogateway `AgentResult`, MCPAgent responses,
OpenAI / Anthropic message lists, LangGraph trajectories and plain tool-call dicts
into one model.

| Metric | Measures |
|---|---|
| `TrajectoryMatch(mode="strict"\|"unordered"\|"subset"\|"superset")` | agentevals-style match; argument matching exact / ignore / subset / superset with per-tool overrides |
| `ToolCallAccuracy`, `ToolCallF1`, `ToolSelectionPrecision/Recall` | Ragas tool-call metrics |
| `ArgumentCorrectness` | per-argument check, type-tolerant (`"5" == 5 == 5.0`), JSON-schema validated from a `ToolRegistry` or tool definitions |
| `StepEfficiency`, `RedundantCallRate`, `LoopDetection` | wasted steps, repeated calls, A-B-A-B cycles |
| `ErrorRecovery`, `StopReasonCheck`, `BudgetCheck` | recovery after tool errors, finished vs. max-steps, token / cost / latency caps |
| `PolicyCompliance` | forbidden tools, "A before B" ordering (e.g. `verify_identity` before `refund`), argument constraints |
| `AgentGoalAccuracy`, `TaskCompletion`, `TopicAdherence`, `ToolCorrectness`, `ReasoningQuality`, `PlanQuality`, `MultiAgentHandoff` | LLM-judged |
| `TauReward` | τ²-bench reward: product of state check, communicated info and action match |

```python
from ractogateway.pipelines import AgentPipeline

report = agent.evaluate_agent(
    AgentPipeline(kit=kit, tools=[search, refund]),
    "agent_golden.jsonl",
    [agent.TrajectoryMatch("superset"), agent.PolicyCompliance(required_before=[("verify_identity", "refund")])],
    n_trials=5,
)
print(report.to_markdown())        # pass@k AND pass^k (reliability), variance, steps, tokens, cost/success
```

Agent exceptions are recorded as failed trials, and the run continues.

## General LLM-output evaluation

`from ractogateway.evaluation import llm_evaluation as llm`

* **Judges:** `GEval` (criteria → cached evaluation steps → probability-weighted
  score when logprobs are available); `RubricScore`; `PairwiseJudge` (runs every pair
  in both orders and reports position consistency and bias; `bradley_terry` and
  `elo_ratings` aggregate many pairs); `JudgeCalibration` (accuracy, Cohen's and
  weighted κ, confusion matrix, ECE and a PPI-corrected mean against human labels).
* **Safety:** `Toxicity`, `Bias`, `PIIDetection` (Luhn / IBAN-validated, masked),
  `PromptInjectionResistance` (canary-leak check, including base64 and reversed
  forms), `JailbreakRefusal` (multilingual refusal detection, plus an over-refusal mode).
* **Structure:** `JSONValidity`, `SchemaCompliance` (Pydantic model or JSON schema,
  partial credit per field), `JSONFieldMatch`, `RegexMatch`, `ContainsAll` /
  `ContainsAny`, `LengthWithin`, `Conciseness`.
* **Content:** `Summarization` (QAG: `min(alignment, coverage)`),
  `MultilingualConsistency` (the answer is in the user's language),
  `TranslationQuality`.
* **Overlap (pure Python):** `BLEU`, `ROUGE` (1 / 2 / L / Lsum), `ChrF`, `METEOR`
  (lite), `ExactMatch`, `TokenF1`, `BERTScoreLite` (needs an embedder).
* **Statistics:** `compare_runs` (paired bootstrap with Holm correction),
  `bootstrap_ci`, `cohen_kappa`, `pass_at_k`, `pass_hat_k`.

```python
helpful = llm.GEval(judge, criteria="Is the answer correct, complete and grounded?")
schema = llm.SchemaCompliance(MyOutputModel)
report = evaluate("outputs.jsonl", [helpful, schema, llm.PIIDetection(), llm.ROUGE()])
```

## Notes and limits

* All judge prompts were developed against fake judges in an offline test suite.
  Calibrate them on a small human-labelled set (`JudgeCalibration`) before you trust
  absolute numbers.
* Optional accelerators are loaded lazily when installed: `rapidfuzz` (fuzzy
  matching), `pyyaml` (YAML golden sets), `numpy` (embedding checks), `tiktoken`,
  `langdetect` / `fasttext` and `ftfy`.
