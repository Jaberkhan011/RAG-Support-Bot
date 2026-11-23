"""Low-level local-LLM chat generation (shared by chat, rewriter, eval, RAGAS judge)."""

import time
from typing import Dict, List, Tuple

import company_supportbot.config as config
import company_supportbot.models as models


def generate_chat(
    messages: List[Dict[str, str]],
    max_new_tokens: int = config.MAX_NEW_TOKENS,
) -> Tuple[str, dict]:
    """Generate a reply with MLX-LM. Returns (text, stats)."""
    model, tokenizer = models.get_llm()
    from mlx_lm import generate

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    with models.model_lock:
        start = time.perf_counter()
        text = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_new_tokens,
            verbose=False,
        )
        generation_s = time.perf_counter() - start

    if not isinstance(text, str):
        raise RuntimeError("The local MLX model returned no text response.")
    input_tokens = len(tokenizer.encode(prompt))
    output_tokens = len(tokenizer.encode(text))

    return text.strip(), {
        "provider": "local",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "generation_ms": round(generation_s * 1000, 2),
        "tokens_per_second": round(output_tokens / generation_s, 2)
        if generation_s > 0
        else 0,
    }
