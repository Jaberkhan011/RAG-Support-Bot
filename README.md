# Company SupportBot

Company SupportBot is a local-first question-answering app for configurable PDF corpora such as ZX Bank and CloudWay-24, with chat, source citations, retrieval evaluation, and RAGAS evaluation.

- **Retrieval:** dense Chroma and BM25 search combined with Reciprocal Rank Fusion
- **Query rewriting:** a local LLM can expand each question before searching
- **Generation:** local Qwen3-4B Instruct MLX through MLX-LM, Gemini, or Groq GPT-OSS/Qwen
- **Retrieval evaluation:** Recall@K, Recall@K/2, Precision@K, Precision@K/2, MRR, nDCG@K, nDCG@K/2, and latency over the supplied query CSV
- **MiniLM reranking:** optional `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking is available for chat, RAGAS, and retrieval evaluation
- **RAGAS evaluation:** faithfulness, answer relevancy, context precision, and context recall, independent of retrieval-only metrics
- **Corpus:** configured PDF corpus indexed on startup; unchanged PDFs reuse their persisted indexes
- **Frontend:** plain HTML, CSS and JavaScript served by FastAPI (no build step)

## How it works

![Company SupportBot system architecture](docs/architecture.svg)

The architecture below shows the shared path used by normal chat and evaluation: retrieval produces a candidate pool, MiniLM can rerank it, and evaluation writes grouped metrics to `results_aggregate.csv`.

```
Configured PDF corpus (auto-indexed at startup)
 └─ extract text per page
     └─ semantic chunking (per page, so every chunk keeps its page number)
         └─ embeddings (all-MiniLM-L6-v2, normalised)
             ├─ Chroma collection (cosine similarity)
             └─ BM25 index (bm25s)

Question
 └─ optionally rewrite with local LLM → original + alternative queries
     └─ dense top-50 (Chroma) + keyword top-50 (BM25)
         └─ Reciprocal Rank Fusion
             └─ optional MiniLM cross-encoder reranking
                 └─ top-K passages → prompt → answer with page citations
```

### Reciprocal Rank Fusion

Each ranked list gives a passage a score of `weight / (60 + rank)`. Scores are summed across lists, so a passage that ranks well in both dense and keyword search rises to the top without comparing cosine similarities against BM25 scores directly.

### Evaluation

The dashboard keeps the two evaluation workflows independent:

- **Retrieval Evaluation** runs search only over every row in the supplied CSV. Its Supporting Facts are mapped to indexed chunks using normalized text, token overlap, and fuzzy matching, with normalized filename stems used to narrow candidates. It reports Recall@K, Precision@K, MRR, nDCG@K, latency, unmatched fact counts, and metrics broken down by `Query Type`.
- **RAGAS Evaluation** generates answers for the same CSV queries and separately scores faithfulness, answer relevancy, and context precision/recall against Supporting Facts mapped to corpus chunks. The CSV has no reference answers, so answer correctness is skipped.
- Both workflows keep historical runs, run comparison, and per-query inspection. RAGAS answer provider and judge can each be local, Gemini, Groq GPT-OSS, or Groq Qwen3.8-27B.

Gold chunk mappings are cached under `data/evaluations/gold_mapping.json` and regenerated when the query CSV, corpus, or matching threshold changes. Approximate text matching can miss paraphrased facts or match similar passages; inspect the reported unmatched supporting facts and per-query results when interpreting scores.

Retrieval runs also write grouped query-type and enterprise metrics to `data/evaluations/results_aggregate.csv` with both `k` and `k/2` cutoffs.

### Results snapshot

The current aggregate export is based on the latest stored ZX Bank retrieval run at `k=10`. Run retrieval evaluation with **MiniLM Cross-Encoder** to refresh these values using reranked results.

| Category | Name | Count | Avg Recall@k | Avg Recall@k/2 | Avg Precision@k | Avg Precision@k/2 | Avg MRR | Avg NDCG@k | Avg NDCG@k/2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| query_type | Analytical | 23 | 0.9130 | 0.8478 | 0.1130 | 0.2087 | 0.7707 | 0.7683 | 0.7461 |
| query_type | Boolean | 40 | 0.6750 | 0.5750 | 0.0775 | 0.1300 | 0.4592 | 0.5038 | 0.4694 |
| query_type | Comparative | 35 | 0.7286 | 0.7143 | 0.0800 | 0.1543 | 0.5933 | 0.6275 | 0.6224 |
| query_type | Descriptive | 58 | 0.8534 | 0.8103 | 0.0914 | 0.1724 | 0.7446 | 0.7536 | 0.7385 |
| query_type | Open-Ended | 26 | 0.8077 | 0.8077 | 0.0808 | 0.1615 | 0.6423 | 0.6838 | 0.6838 |
| query_type | Procedural | 61 | 0.8306 | 0.7732 | 0.0934 | 0.1738 | 0.6458 | 0.6731 | 0.6544 |
| query_type | Temporal | 4 | 0.2500 | 0.2500 | 0.0250 | 0.0500 | 0.0625 | 0.1077 | 0.1077 |
| enterprise | ZX Bank | 247 | 0.7922 | 0.7436 | 0.0879 | 0.1636 | 0.6331 | 0.6590 | 0.6424 |

> A local model can be a noisy RAGAS judge. It sometimes fails to return the structured output RAGAS expects, which shows up as `n/a`. Choose Gemini or Groq for cloud judging.

Gemini and Groq use their respective keys entered under Settings or `GOOGLE_API_KEY` / `GROQ_API_KEY` from the environment.

## Project structure

```
pyproject.toml
src/
  company_supportbot/
    main.py               FastAPI app and corpus startup
    config.py             Settings and runtime-data paths
    models.py             Lazy model loading
    schemas.py            Request models
    state.py              Active corpus state
    documents.py          Read-only corpus document metadata
    api/
      routes_core.py      /, /api/status, /api/corpus, /api/chat
      routes_documents.py /api/documents listing, source PDF and reindex
      routes_eval.py      /api/eval/* retrieval and RAGAS workflows
    ingestion/
      indexing.py         PDF extraction, chunking, and per-file index caching
    retrieval/
      chroma_store.py      Chroma collection and persistence
      bm25_store.py       BM25 index
      hybrid.py           Dense + keyword retrieval, rank fusion, and modes
      reranker.py         Lazy MiniLM cross-encoder reranking
      query_rewriter.py   Multi-query rewriting
      pipeline.py         Query rewriting and retrieval pipeline
    generation/
      service.py          Context building and answer generation
      local_llm.py        Local model generation
      prompts.py          Prompt text
    evaluation/
      query_dataset.py    CSV loading and cached gold-chunk mapping
      ragas_eval.py       Answer generation and RAGAS scoring
      retrieval_eval.py   Retrieval-only metrics and history
      retrieval_metrics.py Ranking metrics for labeled chunks
      aggregate_results.py Grouped CSV metrics export
      jobs.py             Background evaluation jobs
    web/static/           Frontend HTML, CSS, and JavaScript
data/
  evaluations/
    datasets/zx_bank_data/pdf/     Active ZX Bank source PDFs
    filtered-query/filtered_zx_bank.csv  Active evaluation queries
    test_out.csv                  Evaluation queries and Supporting Facts
    gold_mapping.json             Cached supporting-fact mappings
    results_aggregate.csv         Grouped retrieval metrics
  vector_dbs/                     Persisted per-PDF indexes
```

## Setup

Requires Python 3.10+, [uv](https://docs.astral.sh/uv/), and the local MLX model (the app loads it from the Hugging Face cache).

To use an MLX model directory already on disk, set `LOCAL_MODEL_PATH` in `.env`. This takes precedence over the Hugging Face cache:

```dotenv
LOCAL_MODEL_PATH="/path/to/Qwen3-4B-Instruct-2507-4bit"
```

Alternatively, download the configured model into the Hugging Face cache once:

```bash
uv sync

# inference then works offline
uv run hf download mlx-community/Qwen3-4B-Instruct-2507-4bit --local-dir ./models/Qwen3-4B-Instruct-2507-4bit

uv run uvicorn company_supportbot.main:app --reload
```

Open http://127.0.0.1:8000.

Install optional integrations with `uv sync --extra google --extra groq` for both cloud providers.

### Corpus and evaluation data

By default, paths are relative to the project root:

- Corpus PDFs: `./data/evaluations/datasets/cloudway24_data` (PDFs currently live in its `pdf/` subfolder)
- Evaluation queries: `./data/evaluations/test_out.csv`

Set either path in `.env` to use another directory or file. For example, on this machine:

```dotenv
CORPUS_DIR="/absolute/path/to/cloudway24_data"
EVAL_QUERIES_CSV="/absolute/path/to/test_out.csv"
```

The configured corpus is indexed automatically during application startup. Chroma collections are persisted below `data/vector_dbs/`; PDFs whose content and indexing settings are unchanged reuse their stored index. Retrieval evaluation excludes queries with unmatched Supporting Facts. RAGAS uses the configured sample limit (50 by default) from the remaining queries.

### Gemini (optional)

Install `langchain-google-genai` and set `GOOGLE_API_KEY` in `.env`, or paste a key into Settings. The key is only sent with the request and isn't saved by the frontend.

### Groq (optional)

Install `langchain-groq` with `uv sync --extra groq` and set `GROQ_API_KEY` in `.env`, or enter a key in Settings. Groq uses `openai/gpt-oss-120b` at temperature `0.1`. Calls from this app are rate-limited to 25 requests per minute per app process. Rate-limit errors are retried up to five times, honoring Groq's retry delay when provided; other errors are not retried. This limit does not include requests made outside this process or by other app processes.

## Configuration

Set these in a `.env` file or the environment. All are optional.

| Variable | Default | Purpose |
|---|---|---|
| `CORPUS_DIR` | `./data/evaluations/datasets/cloudway24_data` | Fixed PDF corpus directory |
| `EVAL_QUERIES_CSV` | `./data/evaluations/test_out.csv` | CSV containing evaluation queries and Supporting Facts |
| `EVAL_GOLD_MATCH_THRESHOLD` | `0.65` | Token-overlap/fuzzy match threshold for mapping Supporting Facts |
| `LOCAL_MODEL` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | Hugging Face repository for the local MLX model |
| `HF_HUB_CACHE` | `~/.cache/huggingface/hub` | Hugging Face cache directory used for the local MLX snapshot |
| `LOCAL_MODEL` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | Hugging Face MLX model repository |
| `LOCAL_MODEL_PATH` | unset | Optional direct path to a local MLX model directory; takes precedence over the Hugging Face cache |
| `LLM_CONTEXT_SIZE` | `8192` | Local model context window |
| `LLM_GPU_LAYERS` | `0` | Layers offloaded to a supported GPU (`-1` for all layers) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Optional candidate reranker |
| `DATA_DIR` | `./data` | Local indexes and evaluation files |
| `CHROMA_COLLECTION` | `chunks` | Persistent Chroma collection name |
| `EVAL_RAGAS_QUERY_LIMIT` | `50` | Maximum evenly-spaced queries scored by RAGAS |
| `TOP_K` / `MAX_TOP_K` | `10` / `30` | Default and maximum passages sent to the model |
| `HYBRID_CANDIDATES` | `50` | Candidates taken from each search method before fusion |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `ORIGINAL_QUERY_WEIGHT` / `REWRITE_QUERY_WEIGHT` | `1.0` / `0.6` | Fusion weights |
| `REWRITE_ENABLED` / `REWRITE_NUM_QUERIES` | `true` / `2` | Query rewriting |
| `MAX_NEW_TOKENS` | `300` | Answer length limit |
| `SEMANTIC_BREAKPOINT_TYPE` / `SEMANTIC_BREAKPOINT_THRESHOLD` | `percentile` / `95` | Semantic chunking |
| `GOOGLE_API_KEY`, `GOOGLE_MODEL` | – / `gemini-3.6-flash` | Gemini provider |
| `GROQ_API_KEY`, `GROQ_MODEL` | – / `openai/gpt-oss-120b` | Groq GPT-OSS provider |
| `GROQ_REQUESTS_PER_MINUTE` | `25` | Per-process GPT-OSS request cap |
| `GROQ_QWEN_MODEL` | `qwen/qwen3.8-27b` | Groq Qwen3.8-27B provider (account quota: 1K RPD / 8K TPM / 200K TPD, enforced by Groq) |
| `GROQ_QWEN_REQUESTS_PER_MINUTE` | `30` | Per-process Groq Qwen request cap |

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/status` | Runtime, model, and active corpus summary |
| GET | `/api/corpus` | Corpus name, document count, chunk count, and readiness |
| POST | `/api/chat` | Ask a question against the whole corpus or use general chat |
| GET | `/api/documents` | List indexed corpus PDFs |
| GET | `/api/documents/{id}/file` | View the source PDF |
| POST | `/api/documents/{id}/reindex` | Re-index one corpus PDF |
| POST | `/api/eval/run` | Run RAGAS evaluation (background job) |
| POST | `/api/eval/retrieval/run` | Run retrieval-only evaluation (background job) |
| GET | `/api/eval/status` | Progress of the running job |
| GET | `/api/eval/set` | Loaded CSV queries and gold-mapping status |
| GET | `/api/eval/results` | Latest RAGAS evaluation results |
| GET | `/api/eval/history` | List RAGAS runs |
| GET | `/api/eval/history/{run_id}` | Inspect a RAGAS run |
| GET | `/api/eval/retrieval/history` | List retrieval runs |
| GET | `/api/eval/retrieval/history/{run_id}` | Inspect a retrieval run |

`POST /api/chat` body:

```json
{
  "question": "What is the Armed Forces Discount?",
  "mode": "rag",
  "provider": "local",
  "top_k": 10,
  "retrieval": "hybrid",
  "rewrite": true
}
```

- `mode`: `rag` (answer from the corpus) or `chat` (general knowledge)
- `provider`: `local`, `google`, `groq` (GPT-OSS) or `groq_qwen` (Qwen3.8-27B)
- `retrieval`: `hybrid`, `dense` or `bm25`

The response includes the answer, rewritten queries, source pages, chunk ids, fused scores, dense and BM25 ranks, and timings.

## Notes and limitations

- Generation runs one request at a time (a lock protects the local model), so chat and evaluation share the same queue.
- Query rewriting adds one extra local-model call per question. Turn it off for faster answers.
- Chat always searches the complete fixed corpus; there is no document-selection workflow.
- Supporting Facts are mapped approximately to chunks. Normalization, filename stems, token overlap, and fuzzy matching help bridge the CSV's `.md` filenames and the corpus PDFs, but unmatched facts are retained and reported rather than silently discarded.
- Evaluation history is saved under `data/evaluations/`; retrieval ranking metrics and RAGAS metrics are presented separately.
- Scanned PDFs without a text layer aren't supported (no OCR).
