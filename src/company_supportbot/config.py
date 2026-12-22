"""Central configuration. Everything tunable lives here (and in .env)."""

import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
API_AUTH_TOKEN = os.getenv("API_AUTH_TOKEN", "").strip()


def _resolve(path: str) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value


def display_name_for_path(path: Path | str) -> str:
    stem = Path(path).name.casefold()
    known = {
        "zx_bank_data": "ZX Bank",
    }
    if stem in known:
        return known[stem]
    cleaned = re.sub(r"[_-]?data$", "", stem, flags=re.IGNORECASE)
    return " ".join(part.capitalize() for part in re.split(r"[_-]+", cleaned) if part)


def dataset_id_for_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    return f"{slug}-csv"


DATA_DIR = _resolve(os.getenv("DATA_DIR", "data"))
CORPUS_DIR = _resolve(os.getenv("CORPUS_DIR", "data/evaluations/datasets/zx_bank_data"))
CORPUS_NAME = os.getenv("CORPUS_NAME") or display_name_for_path(CORPUS_DIR)
DATASET_ID = dataset_id_for_name(CORPUS_NAME)
EVAL_QUERIES_CSV = _resolve(
    os.getenv(
        "EVAL_QUERIES_CSV",
        "data/evaluations/filtered-query/filtered_zx_bank.csv",
    )
)
FRONTEND_DIST_DIR = Path(__file__).resolve().parent / "frontend_dist"
EVAL_DIR = DATA_DIR / "evaluations"
RETRIEVAL_EVAL_DIR = EVAL_DIR / "retrieval_runs"
RETRIEVAL_BASELINE_DIR = EVAL_DIR / "retrieval_baselines"
CORPUS_CATALOG_PATH = DATA_DIR / "corpus_catalog.json"
GOLD_MAPPING_PATH = EVAL_DIR / "gold_mapping.json"
RESULTS_AGGREGATE_PATH = EVAL_DIR / "results_aggregate.csv"
for _directory in (
    EVAL_DIR,
    RETRIEVAL_EVAL_DIR,
    RETRIEVAL_BASELINE_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)


# ---- Models -------------------------------------------------------------
MODEL_NAME = os.getenv("LOCAL_MODEL", "qwen3.5:4b-mlx")
MODEL_FILE = "Ollama model"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
LLM_CONTEXT_SIZE = int(os.getenv("LLM_CONTEXT_SIZE", "8192"))
LLM_GPU_LAYERS = int(os.getenv("LLM_GPU_LAYERS", "0"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto").strip().lower()
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.6-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_QWEN_MODEL = os.getenv("GROQ_QWEN_MODEL", "qwen/qwen3.8-27b")
GROQ_REQUESTS_PER_MINUTE = int(os.getenv("GROQ_REQUESTS_PER_MINUTE", "25"))
GROQ_QWEN_REQUESTS_PER_MINUTE = int(os.getenv("GROQ_QWEN_REQUESTS_PER_MINUTE", "30"))

# ---- Retrieval ----------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", "5"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "30"))
HYBRID_CANDIDATES = int(os.getenv("HYBRID_CANDIDATES", "30"))
RRF_K = int(os.getenv("RRF_K", "30"))
ORIGINAL_QUERY_WEIGHT = float(os.getenv("ORIGINAL_QUERY_WEIGHT", "1.0"))
REWRITE_QUERY_WEIGHT = float(os.getenv("REWRITE_QUERY_WEIGHT", "0.6"))

# ---- Query rewriting ----------------------------------------------------
REWRITE_ENABLED = os.getenv("REWRITE_ENABLED", "true").lower() == "true"
REWRITE_NUM_QUERIES = int(os.getenv("REWRITE_NUM_QUERIES", "2"))
REWRITE_MAX_NEW_TOKENS = int(os.getenv("REWRITE_MAX_NEW_TOKENS", "96"))

# ---- Corpus routing and parent context -------------------------------
ROUTING_ENABLED = os.getenv("ROUTING_ENABLED", "true").lower() == "true"
ROUTER_MODEL = os.getenv("ROUTER_MODEL", MODEL_NAME)
ROUTER_TIMEOUT_SECONDS = float(os.getenv("ROUTER_TIMEOUT_SECONDS", "20"))
ROUTING_MAX_FILES = int(os.getenv("ROUTING_MAX_FILES", "3"))
ROUTING_MIN_CONFIDENCE = float(os.getenv("ROUTING_MIN_CONFIDENCE", "0.55"))
PARENT_MAX_COUNT = int(os.getenv("PARENT_MAX_COUNT", "5"))
PARENT_CONTEXT_MAX_CHARS = int(os.getenv("PARENT_CONTEXT_MAX_CHARS", "24000"))
INDEX_HIERARCHY_VERSION = "recursive-v1-parent-page-v1-catalog-v1"

# ---- Generation ---------------------------------------------------------
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "300"))

# ---- Recursive character chunking --------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than 0.")
if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be non-negative and less than CHUNK_SIZE.")

# ---- Evaluation ---------------------------------------------------------
EVAL_GOLD_MATCH_THRESHOLD = float(os.getenv("EVAL_GOLD_MATCH_THRESHOLD", "0.65"))
