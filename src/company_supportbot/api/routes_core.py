"""Status and chat routes."""

import os
import time

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

import company_supportbot.config as config
import company_supportbot.models as models
from company_supportbot.api.auth import require_api_access
from company_supportbot.documents import list_documents
from company_supportbot.generation.prompts import CHAT_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT
from company_supportbot.generation.service import (
    GOOGLE_AVAILABLE,
    GROQ_AVAILABLE,
    build_context,
    generate,
)
from company_supportbot.retrieval.pipeline import retrieve_documents
from company_supportbot.schemas import ChatRequest
from company_supportbot.state import record_query, state

router = APIRouter(dependencies=[Depends(require_api_access)])


@router.get("/")
def index():
    frontend_index = config.FRONTEND_DIST_DIR / "index.html"
    return FileResponse(frontend_index)


@router.get("/api/status")
def status():
    store = state.store
    documents = list_documents()
    return {
        "local_model": config.MODEL_NAME,
        "local_model_file": config.MODEL_FILE,
        "ollama_host": config.OLLAMA_HOST,
        "local_model_available": models.local_model_available(),
        "local_model_loaded": models.llm_device() != "not loaded",
        "embedding_model": config.EMBEDDING_MODEL,
        "google_model": config.GOOGLE_MODEL,
        "groq_model": config.GROQ_MODEL,
        "groq_qwen_model": config.GROQ_QWEN_MODEL,
        "rag_loaded": store is not None,
        "pdf": state.pdf_name,
        "corpus_name": state.pdf_name,
        "collection": store.name if store else None,
        "chunks": store.count() if store else 0,
        "indexed_documents": len(documents),
        "total_chunks": sum(document["chunks"] for document in documents),
        "google_available": GOOGLE_AVAILABLE,
        "google_configured": bool(
            os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        ),
        "groq_available": GROQ_AVAILABLE,
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
        "groq_max_rpm": config.GROQ_REQUESTS_PER_MINUTE,
        "groq_qwen_max_rpm": config.GROQ_QWEN_REQUESTS_PER_MINUTE,
        "device": models.llm_device(),
        "vector_store": "pgvector",
        "retrieval_default": "hybrid",
        "top_k_default": config.TOP_K,
        "top_k_max": config.MAX_TOP_K,
        "rewrite_default": config.REWRITE_ENABLED,
        "recent_query_provider": state.recent_query_provider,
        "recent_query_latency_ms": state.recent_query_latency_ms,
    }


@router.get("/api/corpus")
def corpus():
    return {
        "name": state.pdf_name or config.CORPUS_NAME,
        "documents": len(state.corpus_documents),
        "chunks": state.store.count() if state.store else 0,
        "ready": state.store is not None,
        "directory": str(config.CORPUS_DIR),
    }


@router.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    mode = request.mode.lower()
    provider = request.provider.lower()
    if mode not in {"rag", "chat"}:
        raise HTTPException(status_code=400, detail="mode must be 'rag' or 'chat'.")
    if provider not in {"local", "google", "groq", "groq_qwen"}:
        raise HTTPException(
            status_code=400,
            detail="provider must be 'local', 'google', 'groq' or 'groq_qwen'.",
        )
    if request.retrieval not in {"hybrid", "dense", "bm25", "cross_encoder"}:
        raise HTTPException(
            status_code=400,
            detail="retrieval must be 'hybrid', 'dense', 'bm25' or 'cross_encoder'.",
        )

    total_start = time.perf_counter()
    retrieval = None
    context = ""
    if mode == "rag":
        if state.store is None:
            raise HTTPException(
                status_code=503, detail="The fixed corpus is not loaded."
            )
        try:
            retrieval = retrieve_documents(
                state.store,
                question,
                k=request.top_k,
                mode=request.retrieval,
                rewrite=request.rewrite,
                route=request.route,
                parent_context=request.parent_context,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        context = build_context(
            retrieval.get("context_documents", retrieval["documents"]),
            retrieval.get("context_metadatas", retrieval["metadatas"]),
        )

    try:
        answer, generation = generate(
            provider,
            question,
            RAG_SYSTEM_PROMPT if mode == "rag" else CHAT_SYSTEM_PROMPT,
            context,
            request.api_key,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    total_ms = (time.perf_counter() - total_start) * 1000
    record_query(provider, total_ms)
    sources = []
    if mode == "rag" and retrieval:
        for index, metadata in enumerate(retrieval["metadatas"]):
            sources.append(
                {
                    "rank": index + 1,
                    "page": metadata.get("page", "Unknown"),
                    "source": metadata.get("source", "Unknown"),
                    "document_name": metadata.get("source", "Unknown"),
                    "document_id": metadata.get("document_id"),
                    "chunk_id": metadata.get("chunk_id", "Unknown"),
                    "distance": retrieval["distances"][index],
                    "score": retrieval["scores"][index],
                    "dense_rank": retrieval["dense_ranks"][index],
                    "bm25_rank": retrieval["bm25_ranks"][index],
                }
            )

    return {
        "answer": answer,
        "mode": mode,
        "provider": provider,
        "retrieval": request.retrieval if mode == "rag" else None,
        "queries": retrieval["queries"] if retrieval else None,
        "routing": retrieval.get("routing") if retrieval else None,
        "sources": sources,
        "timing": {
            "retrieval": retrieval["timing"] if retrieval else None,
            "generation": generation,
            "total_ms": round(total_ms, 2),
        },
    }
