"""Optional LLM document router with strict validation and global fallback."""

import json
import math
from dataclasses import dataclass
from urllib.request import Request, urlopen

import company_supportbot.config as config
from company_supportbot.retrieval.catalog import CorpusCatalog


@dataclass(frozen=True)
class RoutingDecision:
    files: list[str]
    confidence: float
    reason: str
    used_fallback: bool


def _normalize_file_retrieval_call(raw: dict) -> dict:
    """Normalize legacy router JSON and a file_retrieval tool-call payload."""
    if not isinstance(raw, dict):
        raise TypeError("router response must be an object")
    tool_calls = raw.get("tool_calls")
    if tool_calls is None:
        return raw
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError("file_retrieval returned no tool call")

    if not isinstance(tool_calls[0], dict):
        raise ValueError("router returned a malformed tool call")
    function = tool_calls[0].get("function")
    if not isinstance(function, dict) or function.get("name") != "file_retrieval":
        raise ValueError("router returned an unexpected tool")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("file_retrieval arguments must be an object")
    return arguments


def _ollama_router(question: str, catalog: CorpusCatalog) -> dict:
    prompt = (
        "Choose the documents most likely to answer the question. Return JSON only in "
        "this tool-call shape: {\"tool_calls\":[{\"function\":{\"name\":"
        "\"file_retrieval\",\"arguments\":{\"files\":[],\"confidence\":0,"
        "\"reason\":\"\"}}}]}. Use exact catalog filenames or aliases in files. "
        "Choose up to three files; choose [] when uncertain.\n\n"
        f"Catalog:\n{catalog.as_prompt_text()}\n\nQuestion: {question}"
    )
    body = json.dumps(
        {"model": config.ROUTER_MODEL, "prompt": prompt, "stream": False, "format": "json"}
    ).encode("utf-8")
    request = Request(
        f"{config.OLLAMA_HOST}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=config.ROUTER_TIMEOUT_SECONDS) as response:
        data = json.loads(response.read().decode("utf-8"))
    return json.loads(data.get("response", "{}"))


def route_query(
    question: str,
    catalog: CorpusCatalog,
    *,
    enabled: bool,
    llm=None,
) -> RoutingDecision:
    if not enabled or not catalog.entries:
        return RoutingDecision([], 0.0, "routing disabled or catalog empty", True)
    try:
        raw = _normalize_file_retrieval_call(
            (llm or _ollama_router)(question=question, catalog=catalog)
        )
        confidence = float(raw.get("confidence", 0.0))
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("router confidence must be between 0 and 1")
        files_value = raw.get("files", [])
        if not isinstance(files_value, list):
            raise ValueError("router files must be an array")
        matched = catalog.by_file_names(files_value)
        files = [entry.file_name for entry in matched[: config.ROUTING_MAX_FILES]]
        if confidence < config.ROUTING_MIN_CONFIDENCE or not files:
            return RoutingDecision([], confidence, str(raw.get("reason", "low confidence")), True)
        return RoutingDecision(files, confidence, str(raw.get("reason", "")), False)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        return RoutingDecision([], 0.0, f"router fallback: {exc}", True)
