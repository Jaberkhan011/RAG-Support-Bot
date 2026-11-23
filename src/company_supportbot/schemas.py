from typing import Optional

from pydantic import BaseModel

import company_supportbot.config as config


class ChatRequest(BaseModel):
    question: str
    mode: str = "rag"          # "rag" | "chat"
    provider: str = "local"    # local | google | groq | groq_qwen
    top_k: int = config.TOP_K
    retrieval: str = "hybrid"  # hybrid | dense | bm25 | cross_encoder
    rewrite: bool = config.REWRITE_ENABLED
    api_key: Optional[str] = None


class RunEvalRequest(BaseModel):
    top_k: int = config.TOP_K
    retrieval: str = "hybrid"
    rewrite: bool = config.REWRITE_ENABLED
    provider: str = "local"   # who answers the questions
    judge: str = "local"      # who judges in RAGAS
    api_key: Optional[str] = None
    judge_api_key: Optional[str] = None


class RunRetrievalEvalRequest(BaseModel):
    top_k: int = config.TOP_K
    retrieval: str = "all"
    rewrite: bool = config.REWRITE_ENABLED
