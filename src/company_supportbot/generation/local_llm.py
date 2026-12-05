"""Low-level local-LLM chat generation shared by chat and query rewriting."""

import json
import time
from typing import Dict, List, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from company_supportbot import config, models


def generate_chat(
    messages: List[Dict[str, str]],
    max_new_tokens: int = config.MAX_NEW_TOKENS,
) -> Tuple[str, dict]:
    """Generate a reply through Ollama with thinking disabled."""
    model = models.get_llm()
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "num_predict": max_new_tokens,
            "num_ctx": config.LLM_CONTEXT_SIZE,
        },
    }
    request = Request(
        f"{config.OLLAMA_HOST}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with models.model_lock:
        start = time.perf_counter()
        try:
            with urlopen(request, timeout=300) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {config.OLLAMA_HOST}. "
                "Start Ollama and ensure the model is pulled."
            ) from exc
        generation_s = time.perf_counter() - start

    message = result.get("message") or {}
    text = message.get("content")
    if not isinstance(text, str):
        raise RuntimeError("The Ollama model returned no text response.")

    input_tokens = result.get("prompt_eval_count", 0)
    output_tokens = result.get("eval_count", len(text.split()))

    return text.strip(), {
        "provider": "local",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "generation_ms": round(generation_s * 1000, 2),
        "tokens_per_second": round(output_tokens / generation_s, 2)
        if generation_s > 0
        else 0,
    }
