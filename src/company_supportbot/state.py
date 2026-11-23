"""Process-wide state for the active fixed corpus."""

from typing import Optional

from company_supportbot.retrieval.chroma_store import ChromaStore
import company_supportbot.config as config


class AppState:
    store: Optional[ChromaStore] = None
    pdf_name: Optional[str] = None
    corpus_documents: list[dict] = []
    corpus_fingerprint: Optional[str] = None
    recent_query_latency_ms: Optional[float] = None
    recent_query_provider: Optional[str] = None


state = AppState()


def set_corpus(store: ChromaStore, documents: list[dict], fingerprint: str) -> None:
    state.store = store
    state.pdf_name = config.CORPUS_NAME
    state.corpus_documents = documents
    state.corpus_fingerprint = fingerprint


def record_query(provider: str, latency_ms: float) -> None:
    state.recent_query_provider = provider
    state.recent_query_latency_ms = round(latency_ms, 2)
