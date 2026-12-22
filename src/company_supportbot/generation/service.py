"""Answer generation (local Qwen or Google) and context building."""

import asyncio
import os
import re
import time
from typing import List, Optional

from langchain_core.rate_limiters import InMemoryRateLimiter

import company_supportbot.config as config

try:
    from langchain_google_genai import ChatGoogleGenerativeAI

    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False

try:
    from groq import RateLimitError
    from langchain_groq import ChatGroq

    GROQ_AVAILABLE = True
except ImportError:
    ChatGroq = None
    GROQ_AVAILABLE = False

GROQ_RATE_LIMIT_RETRIES = 5
GROQ_RATE_LIMITER = InMemoryRateLimiter(
    requests_per_second=config.GROQ_REQUESTS_PER_MINUTE / 60,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)
GROQ_QWEN_RATE_LIMITER = InMemoryRateLimiter(
    requests_per_second=config.GROQ_QWEN_REQUESTS_PER_MINUTE / 60,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)


def _groq_retry_delay(exc: Exception, attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {})
    retry_after_ms = headers.get("retry-after-ms")
    if retry_after_ms is not None:
        try:
            return max(0.0, float(retry_after_ms) / 1000)
        except (TypeError, ValueError):
            pass

    retry_after = headers.get("retry-after")
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            pass

    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*s", str(exc), re.IGNORECASE)
    if match:
        return float(match.group(1))
    return min(2**attempt, 60)


def _run_groq_call(call, rate_limiter):
    for attempt in range(GROQ_RATE_LIMIT_RETRIES + 1):
        try:
            return call()
        except RateLimitError as exc:
            if attempt == GROQ_RATE_LIMIT_RETRIES:
                raise
            delay = _groq_retry_delay(exc, attempt)
            print(f"[GROQ] rate limited; retrying in {delay:.2f}s")
            time.sleep(delay)
            if rate_limiter:
                rate_limiter.acquire()


async def _run_async_groq_call(call, rate_limiter):
    for attempt in range(GROQ_RATE_LIMIT_RETRIES + 1):
        try:
            return await call()
        except RateLimitError as exc:
            if attempt == GROQ_RATE_LIMIT_RETRIES:
                raise
            delay = _groq_retry_delay(exc, attempt)
            print(f"[GROQ] rate limited; retrying in {delay:.2f}s")
            await asyncio.sleep(delay)
            if rate_limiter:
                await rate_limiter.aacquire()


if GROQ_AVAILABLE:

    class RateLimitedChatGroq(ChatGroq):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return _run_groq_call(
                lambda: super(RateLimitedChatGroq, self)._generate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                ),
                self.rate_limiter,
            )

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            async def call():
                return await super(RateLimitedChatGroq, self)._agenerate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                )

            return await _run_async_groq_call(call, self.rate_limiter)

else:
    RateLimitedChatGroq = None


def build_context(documents: List[str], metadatas: List[dict]) -> str:
    parts = []
    for i, (document, metadata) in enumerate(zip(documents, metadatas), start=1):
        metadata = metadata or {}
        parts.append(
            f"[Source {i}]\n"
            f"Document: {metadata.get('source', 'Unknown')}\n"
            f"Page: {metadata.get('page', 'Unknown')}\n"
            f"Chunk: {metadata.get('chunk_id', metadata.get('matched_child_ids', 'Unknown'))}\n\n"
            f"{document}"
        )
    return "\n\n".join(parts)


def generate_local(question: str, system_prompt: str, context: str = ""):
    from company_supportbot.generation.local_llm import generate_chat

    user_prompt = (
        f"Context:\n\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
        if context
        else question
    )
    return generate_chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )


def generate_google(
    question: str,
    system_prompt: str,
    context: str = "",
    api_key: Optional[str] = None,
    *,
    max_tokens: Optional[int] = None,
    retries: int = 6,
    response_mime_type: Optional[str] = None,
    response_schema: Optional[dict] = None,
):
    if not GOOGLE_AVAILABLE:
        raise RuntimeError(
            "Google provider is not installed. Run: pip install langchain-google-genai"
        )

    key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Google API key is required.")

    if context:
        prompt = (
            f"{system_prompt}\n\nContext:\n{context}\n\n"
            f"Question:\n{question}\n\nAnswer:"
        )
    else:
        prompt = f"{system_prompt}\n\nQuestion:\n{question}\n\nAnswer:"

    start = time.perf_counter()
    model = ChatGoogleGenerativeAI(
        model=config.GOOGLE_MODEL,
        google_api_key=key,
        temperature=0.1,
        max_tokens=max_tokens,
        retries=retries,
        response_mime_type=response_mime_type,
        response_schema=response_schema,
        n=1,
    )
    response = model.invoke(prompt)
    generation_ms = (time.perf_counter() - start) * 1000

    content = response.content
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        text = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ).strip()
    else:
        text = ""
    if not text:
        raise RuntimeError("The Google model returned no text response.")

    return text, {
        "provider": "google",
        "generation_ms": round(generation_ms, 2),
    }


def create_groq_model(
    api_key: Optional[str] = None,
    *,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None,
):
    if not GROQ_AVAILABLE:
        raise RuntimeError(
            "Groq provider is not installed. Run: uv sync --extra groq"
        )

    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("Groq API key is required.")

    model = model or config.GROQ_MODEL
    rate_limiter = (
        GROQ_QWEN_RATE_LIMITER if model == config.GROQ_QWEN_MODEL
        else GROQ_RATE_LIMITER
    )
    kwargs = {
        "model": model,
        "api_key": key,
        "temperature": 0.1,
        "reasoning_effort": "low",
        "n": 1,
        "max_tokens": max_tokens,
        "max_retries": 0,
        "rate_limiter": rate_limiter,
    }
    return RateLimitedChatGroq(**kwargs)


def generate_groq(
    question: str,
    system_prompt: str,
    context: str = "",
    api_key: Optional[str] = None,
    *,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None,
):
    if context:
        prompt = (
            f"{system_prompt}\n\nContext:\n{context}\n\n"
            f"Question:\n{question}\n\nAnswer:"
        )
    else:
        prompt = f"{system_prompt}\n\nQuestion:\n{question}\n\nAnswer:"

    start = time.perf_counter()
    model_kwargs = {"model": model} if model else {}
    response = create_groq_model(
        api_key, max_tokens=max_tokens, **model_kwargs
    ).invoke(prompt)
    generation_ms = (time.perf_counter() - start) * 1000

    content = response.content
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        text = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ).strip()
    else:
        text = ""
    if not text:
        raise RuntimeError("The Groq model returned no text response.")

    return text, {
        "provider": "groq_qwen" if model == config.GROQ_QWEN_MODEL else "groq",
        "model": model or config.GROQ_MODEL,
        "generation_ms": round(generation_ms, 2),
    }


def generate(provider: str, question: str, system_prompt: str,
             context: str = "", api_key: Optional[str] = None):
    if provider == "local":
        return generate_local(question, system_prompt, context)
    if provider == "google":
        return generate_google(question, system_prompt, context, api_key)
    if provider == "groq":
        return generate_groq(question, system_prompt, context, api_key)
    if provider == "groq_qwen":
        return generate_groq(
            question,
            system_prompt,
            context,
            api_key,
            model=config.GROQ_QWEN_MODEL,
        )
    raise ValueError(f"Unsupported generation provider: {provider}")
