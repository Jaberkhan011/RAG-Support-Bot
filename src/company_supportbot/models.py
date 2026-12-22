"""Lazy singletons for the embedding model and the local LLM."""

import json
import time
from threading import Lock
from urllib.error import URLError
from urllib.request import urlopen

import company_supportbot.config as config

# Heavy imports (torch / transformers / sentence-transformers) are done
# inside the loaders so that importing this module stays cheap.

_embedder = None
_load_lock = Lock()

# Serialises all local-LLM generation (chat and query rewriting).
model_lock = Lock()


def _embedding_device() -> str:
    """Resolve the embedding runtime on macOS, CUDA hosts, or CPU containers."""
    if config.EMBEDDING_DEVICE != "auto":
        return config.EMBEDDING_DEVICE
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_embedder():
    """Raw SentenceTransformer on the configured device."""
    global _embedder
    with _load_lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer

            print("Loading SentenceTransformer...")
            start = time.perf_counter()
            _embedder = SentenceTransformer(
                config.EMBEDDING_MODEL, device=_embedding_device()
            )
            print(f"SentenceTransformer loaded: {time.perf_counter() - start:.2f}s")
    return _embedder


def get_llm():
    """Return the configured Ollama model name."""
    return config.MODEL_NAME


def llm_device() -> str:
    return "ollama"


def local_model_available() -> bool:
    try:
        with urlopen(f"{config.OLLAMA_HOST}/api/tags", timeout=2) as response:
            tags = json.loads(response.read().decode("utf-8"))
        return any(
            model.get("name") == config.MODEL_NAME
            or model.get("model") == config.MODEL_NAME
            for model in tags.get("models", [])
        )
    except (URLError, TimeoutError, json.JSONDecodeError, OSError):
        return False


def load_embedding_only():
    """Startup helper: load the embedding model; Ollama loads on demand."""
    get_embedder()
