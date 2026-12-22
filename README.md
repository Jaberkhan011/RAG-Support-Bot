# Company SupportBot

Company SupportBot is a local-first question-answering app for configurable PDF corpora, with chat, source citations, and retrieval evaluation.

- **Retrieval:** pgvector dense search and BM25 search combined with Reciprocal Rank Fusion
- **Query rewriting:** a local LLM can expand each question before searching
- **Generation:** local Qwen3.5 4B through Ollama, Gemini, or Groq GPT-OSS/Qwen
- **Retrieval evaluation:** Recall@K, Recall@K/2, Precision@K, Precision@K/2, MRR, nDCG@K, nDCG@K/2, and latency over the supplied query CSV
- **MiniLM reranking:** optional `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking is available for chat and retrieval evaluation
- **Corpus:** configured PDF corpus indexed on startup; unchanged PDFs reuse their persisted indexes
- **Frontend:** customer-facing React + TypeScript + Tailwind CSS UI, built by Vite and served by FastAPI

## How it works

![Company SupportBot system architecture](docs/architecture.svg)

The architecture below shows the shared path used by normal chat and evaluation: retrieval produces a candidate pool, MiniLM can rerank it, and evaluation writes grouped metrics to `results_aggregate.csv`.

```
Configured PDF corpus (auto-indexed at startup)
 └─ extract text per page
     └─ recursive character chunking (per page, so every chunk keeps its page number)
         └─ embeddings (all-MiniLM-L6-v2, normalised)
             ├─ pgvector collection (cosine similarity)
             └─ BM25 index (bm25s)

Question
 └─ optionally rewrite with local LLM → original + alternative queries
     └─ dense top-50 (pgvector) + keyword top-50 (BM25)
         └─ Reciprocal Rank Fusion
             └─ optional MiniLM cross-encoder reranking
                 └─ top-K passages → prompt → answer with page citations
```

### Reciprocal Rank Fusion

Each ranked list gives a passage a score of `weight / (60 + rank)`. Scores are summed across lists, so a passage that ranks well in both dense and keyword search rises to the top without comparing cosine similarities against BM25 scores directly.

### Evaluation

The evaluation API keeps the two workflows independent:

- **Retrieval Evaluation** runs search only over every row in the supplied CSV. Its Supporting Facts are mapped to indexed chunks using normalized text, token overlap, and fuzzy matching, with normalized filename stems used to narrow candidates. It reports Recall@K, Precision@K, MRR, nDCG@K, latency, unmatched fact counts, and metrics broken down by `Query Type`.
- Retrieval evaluation keeps historical runs, run comparison, and per-query inspection.

Gold chunk mappings are cached under `data/evaluations/gold_mapping.json` and regenerated when the query CSV, corpus, or matching threshold changes. Approximate text matching can miss paraphrased facts or match similar passages; inspect the reported unmatched supporting facts and per-query results when interpreting scores.

Retrieval runs also write grouped query-type and enterprise metrics to `data/evaluations/results_aggregate.csv` with both `k` and `k/2` cutoffs.

### Best retrieval result

The strongest stored ZX Bank run is the **all-method** comparison at `k=10` (`326` queries, run `20261208_141704_124648_3c0492`). Hybrid rank fusion gave the best recall and precision, while MiniLM reranking gave the highest MRR and nDCG.

| Method | Recall@10 | Precision@10 | MRR | nDCG@10 | Avg latency |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.8610 | 0.0960 | 0.6506 | 0.6868 | 7.31 ms |
| Dense | 0.7152 | 0.0794 | 0.5575 | 0.5822 | 7.30 ms |
| Hybrid (RRF) | **0.7922** | **0.0879** | 0.6331 | 0.6590 | 7.46 ms |
| MiniLM reranker | 0.7841 | 0.0874 | **0.6834** | **0.6924** | 244.996 ms |

### Results snapshot

The current aggregate export is based on the latest stored ZX Bank retrieval run at `k=10`. Run retrieval evaluation with **MiniLM Cross-Encoder** to refresh these values using reranked results.

| Category | Name | Count | Avg Recall@k | Avg Recall@k/2 | Avg Precision@k | Avg Precision@k/2 | Avg MRR | Avg NDCG@k | Avg NDCG@k/2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| query_type | Analytical | 43 | 0.5116 | 0.4767 | 0.0628 | 0.1163 | 0.4355 | 0.4342 | 0.4223 |
| query_type | Boolean | 54 | 0.5000 | 0.4259 | 0.0574 | 0.0963 | 0.3401 | 0.3732 | 0.3477 |
| query_type | Comparative | 51 | 0.5392 | 0.5294 | 0.0588 | 0.1137 | 0.4235 | 0.4528 | 0.4493 |
| query_type | Descriptive | 65 | 0.7769 | 0.7385 | 0.0831 | 0.1569 | 0.6798 | 0.6878 | 0.6743 |
| query_type | Open-Ended | 28 | 0.7857 | 0.7500 | 0.0786 | 0.1500 | 0.6009 | 0.6463 | 0.6350 |
| query_type | Procedural | 78 | 0.6624 | 0.6175 | 0.0744 | 0.1385 | 0.5114 | 0.5345 | 0.5198 |
| query_type | Temporal | 7 | 0.1429 | 0.1429 | 0.0143 | 0.0286 | 0.0357 | 0.0615 | 0.0615 |
| enterprise | ZX Bank | 326 | 0.6186 | 0.5787 | 0.0684 | 0.1270 | 0.4903 | 0.5118 | 0.4983 |

Gemini and Groq use `GOOGLE_API_KEY` / `GROQ_API_KEY` from the environment.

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
      routes_eval.py      /api/eval/* retrieval evaluation workflows
    database/
      pgvector_store.py    PostgreSQL/pgvector corpus store
      models.py            Corpus, document, chunk, and parent schema
    ingestion/
      indexing.py         PDF extraction, chunking, and pgvector corpus loading
    retrieval/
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
      retrieval_eval.py   Retrieval-only metrics and history
      retrieval_metrics.py Ranking metrics for labeled chunks
      aggregate_results.py Grouped CSV metrics export
      jobs.py             Background evaluation jobs
    frontend_dist/        Built customer-facing React UI
data/
  evaluations/
    datasets/zx_bank_data/pdf/     Active ZX Bank source PDFs
    filtered-query/filtered_zx_bank.csv  Active evaluation queries
    gold_mapping.json             Cached supporting-fact mappings
    results_aggregate.csv         Grouped retrieval metrics
```

## Setup

Requires Python 3.10+, [uv](https://docs.astral.sh/uv/), and Ollama.

Install/pull the configured local model and start PostgreSQL once:

```bash
uv sync
ollama pull qwen3.5:4b-mlx
cp .env.example .env
cp .env.docker.example .env.docker
```

Set the same local PostgreSQL password in `.env` and `.env.docker`, then
start the database and apply migrations:

```bash
docker compose --env-file .env.docker up -d db migrate
uv run uvicorn company_supportbot.main:app --reload
```

For non-local deployments, set `ENVIRONMENT=production` and `API_AUTH_TOKEN`.
The production startup refuses to run without a token. The customer UI does not
expose authentication controls, so deployment proxies should supply the bearer
token for `/api/*` requests. Evaluation and reindex routes require the same
token.

Open http://127.0.0.1:8000.

### Frontend development

The production UI is built from `frontend/` and served by FastAPI. Install Node.js 22+, then:

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

In a second terminal, start FastAPI with the setup command above. Vite proxies `/api` calls to `http://127.0.0.1:8000`; open http://127.0.0.1:5173. To produce the FastAPI-served UI, run `pnpm build` in `frontend/` and restart the backend.

Install optional integrations with `uv sync --extra google --extra groq` for both cloud providers.

### Corpus and evaluation data

By default, paths are relative to the project root:

- Corpus PDFs: `./data/evaluations/datasets/zx_bank_data` (PDFs currently live in its `pdf/` subfolder)
- Evaluation queries: `./data/evaluations/filtered-query/filtered_zx_bank.csv`

Set either path in `.env` to use another directory or file. For example, on this machine:

```dotenv
CORPUS_DIR="/absolute/path/to/zx_bank_data"
EVAL_QUERIES_CSV="/absolute/path/to/filtered_zx_bank.csv"
```

The configured corpus is indexed automatically during application startup. The pgvector corpus is persisted in PostgreSQL and reused when its fingerprint matches. Retrieval evaluation keeps queries with unmatched Supporting Facts for auditability and excludes them from scored aggregates.

### Gemini (optional)

Install `langchain-google-genai` and set `GOOGLE_API_KEY` in `.env`.

### Groq (optional)

Install `langchain-groq` with `uv sync --extra groq` and set `GROQ_API_KEY` in `.env`. Groq uses `openai/gpt-oss-120b` at temperature `0.1`. Calls from this app are rate-limited to 25 requests per minute per app process. Rate-limit errors are retried up to five times, honoring Groq's retry delay when provided; other errors are not retried. This limit does not include requests made outside this process or by other app processes.

## Configuration

Set these in a `.env` file or the environment. All are optional.

| Variable | Default | Purpose |
|---|---|---|
| `CORPUS_DIR` | `./data/evaluations/datasets/zx_bank_data` | Fixed PDF corpus directory |
| `EVAL_QUERIES_CSV` | `./data/evaluations/filtered-query/filtered_zx_bank.csv` | CSV containing evaluation queries and Supporting Facts |
| `EVAL_GOLD_MATCH_THRESHOLD` | `0.65` | Token-overlap/fuzzy match threshold for mapping Supporting Facts |
| `LOCAL_MODEL` | `qwen3.5:4b-mlx` | Ollama model name used for local generation |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server base URL |
| `LLM_CONTEXT_SIZE` | `8192` | Local model context window |
| `LLM_GPU_LAYERS` | `0` | Layers offloaded to a supported GPU (`-1` for all layers) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `EMBEDDING_DEVICE` | `auto` | Embedding runtime (`auto`, `cpu`, `cuda` or `mps`) |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Optional candidate reranker |
| `DATA_DIR` | `./data` | Local evaluation files |
| `DATABASE_URL` | – | PostgreSQL connection URL required for pgvector |
| `TOP_K` / `MAX_TOP_K` | `5` / `30` | Default and maximum passages sent to the model |
| `HYBRID_CANDIDATES` | `50` | Candidates taken from each search method before fusion |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `ORIGINAL_QUERY_WEIGHT` / `REWRITE_QUERY_WEIGHT` | `1.0` / `0.6` | Fusion weights |
| `REWRITE_ENABLED` / `REWRITE_NUM_QUERIES` | `true` / `2` | Query rewriting |
| `MAX_NEW_TOKENS` | `300` | Answer length limit |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Recursive character chunking |
| `GOOGLE_API_KEY`, `GOOGLE_MODEL` | – / `gemini-3.6-flash` | Gemini provider |
| `GROQ_API_KEY`, `GROQ_MODEL` | – / `openai/gpt-oss-120b` | Groq GPT-OSS provider |
| `GROQ_REQUESTS_PER_MINUTE` | `25` | Per-process GPT-OSS request cap |
| `GROQ_QWEN_MODEL` | `qwen/qwen3.8-27b` | Groq Qwen3.8-27B provider (account quota: 1K RPD / 8K TPM / 200K TPD, enforced by Groq) |
| `GROQ_QWEN_REQUESTS_PER_MINUTE` | `30` | Per-process Groq Qwen request cap |

## Docker and PostgreSQL/pgvector

The local Compose stack runs the FastAPI app, PostgreSQL 16 with pgvector, and an Alembic migration job. PostgreSQL is the only vector store; dense search uses pgvector while BM25 remains in memory.

Copy `.env.docker.example` to `.env.docker`, set a URL-safe local `POSTGRES_PASSWORD`, and point `CORPUS_HOST_DIR` at the PDF directory. Then start the stack:

```bash
cp .env.docker.example .env.docker
docker compose --env-file .env.docker up --build
```

The app is available at http://127.0.0.1:8000. PostgreSQL data persists in `postgres-data`, application indexes and evaluation files in `app-data`, and downloaded embedding models in `huggingface-cache`. The corpus PDFs and evaluation CSV are mounted read-only from the host. Ollama runs on the host and is reached at `host.docker.internal:11434` by default. The Linux lockfile uses CPU-only PyTorch to keep CUDA libraries out of the image. CUDA needs a separate CUDA-enabled dependency source and image; changing `EMBEDDING_DEVICE` alone is not enough.

The migration runs automatically before the API container starts. On startup, the app compares the corpus fingerprint with PostgreSQL and reuses the pgvector corpus when it matches. Changed PDFs rebuild the corpus and replace that corpus's rows.

For local frontend iteration, Vite can still run on the host while FastAPI runs in Compose: open port 8000 and run `pnpm dev` inside `frontend/`.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/status` | Runtime, model, and active corpus summary |
| GET | `/api/corpus` | Corpus name, document count, chunk count, and readiness |
| POST | `/api/chat` | Ask a question against the whole corpus or use general chat |
| GET | `/api/documents` | List indexed corpus PDFs |
| GET | `/api/documents/{id}/file` | View the source PDF |
| POST | `/api/documents/{id}/reindex` | Re-index one corpus PDF |
| POST | `/api/eval/retrieval/run` | Run retrieval-only evaluation (background job) |
| GET | `/api/eval/status` | Progress of the running job |
| GET | `/api/eval/set` | Loaded CSV queries and gold-mapping status |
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
- Retrieval evaluation history is saved under `data/evaluations/`.
- Scanned PDFs without a text layer aren't supported (no OCR).
