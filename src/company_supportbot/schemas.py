from typing import Literal, Optional

from pydantic import BaseModel, Field

import company_supportbot.config as config


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=20_000)
    mode: Literal["rag", "chat"] = "rag"
    provider: Literal["local", "google", "groq", "groq_qwen"] = "local"
    top_k: int = Field(default=config.TOP_K, ge=1, le=config.MAX_TOP_K)
    retrieval: Literal["hybrid", "dense", "bm25", "cross_encoder"] = "hybrid"
    rewrite: bool = config.REWRITE_ENABLED
    route: bool = config.ROUTING_ENABLED
    parent_context: bool = True
    api_key: Optional[str] = Field(default=None, max_length=4096)


class RunRetrievalEvalRequest(BaseModel):
    top_k: int = Field(default=config.TOP_K, ge=1, le=config.MAX_TOP_K)
    retrieval: Literal[
        "hybrid", "dense", "bm25", "cross_encoder", "corpus-catalog", "all"
    ] = "all"
    rewrite: bool = config.REWRITE_ENABLED
    route: bool = False
    parent_context: bool = False
