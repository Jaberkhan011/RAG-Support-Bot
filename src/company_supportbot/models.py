"""Lazy singletons for the embedding model and the local LLM."""

import time
from pathlib import Path
from threading import Lock

import company_supportbot.config as config

# Heavy imports (torch / transformers / sentence-transformers) are done
# inside the loaders so that importing this module stays cheap.

_embedder = None
_lc_embedder = None
_llm = None

_load_lock = Lock()

# Serialises *all* local-LLM generation (chat, rewriter, eval, RAGAS judge).
model_lock = Lock()


def _cached_mlx_snapshot() -> Path | None:
    """Return the newest cached snapshot under ~/.cache/huggingface/hub."""
    repo_dir = config.HF_HUB_CACHE / (
        "models--" + config.MODEL_NAME.replace("/", "--")
    )
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = [path for path in snapshots.iterdir() if path.is_dir()]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def get_embedder():
    """Raw SentenceTransformer (CPU)."""
    global _embedder
    with _load_lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer

            print("Loading SentenceTransformer...")
            start = time.perf_counter()
            _embedder = SentenceTransformer(
                config.EMBEDDING_MODEL, device="cpu")
            print(
                f"SentenceTransformer loaded: {time.perf_counter() - start:.2f}s")
    return _embedder


def get_langchain_embedder():
    """LangChain wrapper (needed by SemanticChunker and RAGAS)."""
    global _lc_embedder
    with _load_lock:
        if _lc_embedder is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            print("Loading LangChain embedding wrapper...")
            _lc_embedder = HuggingFaceEmbeddings(
                model_name=config.EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
    return _lc_embedder


def get_llm():
    """Load the local MLX model and tokenizer on first use."""
    global _llm
    with _load_lock:
        if _llm is None:
            from mlx_lm import load

            print("Loading local MLX model...")
            start = time.perf_counter()
            if config.LOCAL_MODEL_PATH is not None:
                model_path = config.LOCAL_MODEL_PATH
                if not model_path.is_dir():
                    raise FileNotFoundError(
                        f"LOCAL_MODEL_PATH does not point to an MLX model directory: {model_path}"
                    )
            else:
                model_path = _cached_mlx_snapshot() or config.MODEL_NAME
            _llm = load(str(model_path))
            print(f"MLX model loaded: {time.perf_counter() - start:.2f}s")
    return _llm


def llm_device() -> str:
    return "mlx" if _llm is not None else "not loaded"


def local_model_available() -> bool:
    if config.LOCAL_MODEL_PATH is not None:
        return config.LOCAL_MODEL_PATH.is_dir()

    from huggingface_hub import try_to_load_from_cache

    cached_path = _cached_mlx_snapshot()
    if cached_path is not None:
        return True
    cached_config = try_to_load_from_cache(config.MODEL_NAME, "config.json")
    return isinstance(cached_config, str) and Path(cached_config).is_file()


def load_embedding_only():
    """Startup helper: load embedders, leave the MLX model lazy."""
    get_embedder()
    get_langchain_embedder()
