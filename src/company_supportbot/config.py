"""Central configuration. Everything tunable lives here (and in .env)."""

import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value


def display_name_for_path(path: Path | str) -> str:
    stem = Path(path).name.casefold()
    known = {
        "cloudway24_data": "CloudWay-24",
        "zx_bank_data": "ZX Bank",
    }
    if stem in known:
        return known[stem]
    cleaned = re.sub(r"[_-]?data$", "", stem, flags=re.I)
    return " ".join(part.capitalize() for part in re.split(r"[_-]+", cleaned) if part)


def dataset_id_for_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    return f"{slug}-csv"


DATA_DIR = _resolve(os.getenv("DATA_DIR", "data"))
CORPUS_DIR = _resolve(
    os.getenv("CORPUS_DIR", "data/evaluations/datasets/cloudway24_data")
)
CORPUS_NAME = os.getenv("CORPUS_NAME") or display_name_for_path(CORPUS_DIR)
DATASET_ID = dataset_id_for_name(CORPUS_NAME)
EVAL_QUERIES_CSV = _resolve(
    os.getenv("EVAL_QUERIES_CSV", "data/evaluations/test_out.csv")
)
VECTOR_DB_ROOT = DATA_DIR / "vector_dbs"
STATIC_DIR = Path(__file__).resolve().parent / "web" / "static"
EVAL_DIR = DATA_DIR / "evaluations"
RETRIEVAL_EVAL_DIR = EVAL_DIR / "retrieval_runs"
GOLD_MAPPING_PATH = EVAL_DIR / "gold_mapping.json"
EVAL_RESULTS_PATH = EVAL_DIR / "latest_results.json"
RESULTS_AGGREGATE_PATH = EVAL_DIR / "results_aggregate.csv"
for _directory in (VECTOR_DB_ROOT, EVAL_DIR, RETRIEVAL_EVAL_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


# ---- Models -------------------------------------------------------------
MODEL_NAME = os.getenv(
    "LOCAL_MODEL", "mlx-community/Qwen3-4B-Instruct-2507-4bit"
)
MODEL_FILE = "MLX model repository"
_local_model_path = os.getenv("LOCAL_MODEL_PATH")
LOCAL_MODEL_PATH = (
    _resolve(os.path.expanduser(_local_model_path)) if _local_model_path else None
)
HF_HUB_CACHE = _resolve(
    os.getenv("HF_HUB_CACHE", "~/.cache/huggingface/hub")
)
LLM_CONTEXT_SIZE = int(os.getenv("LLM_CONTEXT_SIZE", "8192"))
LLM_GPU_LAYERS = int(os.getenv("LLM_GPU_LAYERS", "0"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.6-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_QWEN_MODEL = os.getenv("GROQ_QWEN_MODEL", "qwen/qwen3.8-27b")
GROQ_REQUESTS_PER_MINUTE = int(os.getenv("GROQ_REQUESTS_PER_MINUTE", "25"))
GROQ_QWEN_REQUESTS_PER_MINUTE = int(
    os.getenv("GROQ_QWEN_REQUESTS_PER_MINUTE", "30")
)

# ---- Chroma -------------------------------------------------------------
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "chunks")

# ---- Retrieval ----------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", "10"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "30"))
HYBRID_CANDIDATES = int(os.getenv("HYBRID_CANDIDATES", "30"))
RRF_K = int(os.getenv("RRF_K", "30"))
ORIGINAL_QUERY_WEIGHT = float(os.getenv("ORIGINAL_QUERY_WEIGHT", "1.0"))
REWRITE_QUERY_WEIGHT = float(os.getenv("REWRITE_QUERY_WEIGHT", "0.6"))

# ---- Query rewriting ----------------------------------------------------
REWRITE_ENABLED = os.getenv("REWRITE_ENABLED", "true").lower() == "true"
REWRITE_NUM_QUERIES = int(os.getenv("REWRITE_NUM_QUERIES", "2"))
REWRITE_MAX_NEW_TOKENS = int(os.getenv("REWRITE_MAX_NEW_TOKENS", "96"))

# ---- Generation ---------------------------------------------------------
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "300"))

# ---- Semantic chunking --------------------------------------------------
SEMANTIC_BREAKPOINT_TYPE = os.getenv("SEMANTIC_BREAKPOINT_TYPE", "percentile")
SEMANTIC_BREAKPOINT_THRESHOLD = float(os.getenv("SEMANTIC_BREAKPOINT_THRESHOLD", "95"))

# ---- Evaluation ---------------------------------------------------------
EVAL_GOLD_MATCH_THRESHOLD = float(os.getenv("EVAL_GOLD_MATCH_THRESHOLD", "0.65"))
EVAL_JUDGE_MAX_NEW_TOKENS = int(os.getenv("EVAL_JUDGE_MAX_NEW_TOKENS", "1024"))
EVAL_RAGAS_QUERY_LIMIT = int(os.getenv("EVAL_RAGAS_QUERY_LIMIT", "50"))
