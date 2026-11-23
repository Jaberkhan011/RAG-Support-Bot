"""Query rewriting with the local LLM (multi-query expansion)."""

import re
import time
from typing import List, Tuple

import company_supportbot.config as config
from company_supportbot.generation.prompts import REWRITE_SYSTEM_PROMPT


def parse_rewrites(text: str, original: str, n: int) -> List[str]:
    """Turn raw LLM output into up to n clean, de-duplicated queries."""
    seen = {original.strip().lower()}
    out: List[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
        line = re.sub(r"^(?:query\s*\d*\s*[:\-]\s*)", "", line, flags=re.I)
        line = line.strip().strip('"').strip("'").strip()
        if len(line) < 3 or line.endswith(":"):
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
        if len(out) >= n:
            break
    return out


def rewrite_query(
    question: str, n: int = config.REWRITE_NUM_QUERIES
) -> Tuple[List[str], float]:
    """Returns (rewrites, elapsed_ms). Never raises: on failure returns []."""
    start = time.perf_counter()
    try:
        from company_supportbot.generation.local_llm import generate_chat

        text, _ = generate_chat(
            [
                {"role": "system",
                    "content": REWRITE_SYSTEM_PROMPT.format(n=n)},
                {"role": "user", "content": question},
            ],
            max_new_tokens=config.REWRITE_MAX_NEW_TOKENS,
        )
        rewrites = parse_rewrites(text, question, n)
    except Exception as exc:
        print(f"[REWRITE] failed, using original query only: {exc}")
        rewrites = []
    return rewrites, (time.perf_counter() - start) * 1000
