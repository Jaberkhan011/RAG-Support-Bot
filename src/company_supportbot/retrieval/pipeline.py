"""Retrieval pipeline: query rewrite -> hybrid search -> result dict."""

import time

import company_supportbot.config as config
import company_supportbot.retrieval.hybrid as hybrid
from company_supportbot.retrieval.catalog import CorpusCatalog, load_catalog
from company_supportbot.retrieval.parent_expansion import expand_child_hits
from company_supportbot.retrieval.query_rewriter import rewrite_query
from company_supportbot.retrieval.router import route_query


def retrieve_documents(
    store,
    query: str,
    k: int = config.TOP_K,
    mode: str = "hybrid",
    rewrite: bool = config.REWRITE_ENABLED,
    route: bool = config.ROUTING_ENABLED,
    parent_context: bool = True,
) -> dict:
    if store is None:
        raise RuntimeError("The fixed corpus is not loaded.")

    k = max(1, min(k, config.MAX_TOP_K))
    start_total = time.perf_counter()

    rewrites, rewrite_ms = ([], 0.0)
    if rewrite:
        rewrites, rewrite_ms = rewrite_query(query)

    queries = [query] + rewrites
    routing_start = time.perf_counter()
    catalog = getattr(store, "catalog", None)
    if not getattr(catalog, "entries", None) and config.CORPUS_CATALOG_PATH.is_file():
        catalog = load_catalog(config.CORPUS_CATALOG_PATH)
    decision = route_query(
        query,
        catalog or CorpusCatalog([]),
        enabled=route,
    )
    route_ms = (time.perf_counter() - routing_start) * 1000
    source_files = set(decision.files) or None
    result = hybrid.search(
        store, queries, top_k=k, mode=mode, source_files=source_files
    )
    if source_files is not None and not result.get("rows"):
        decision = type(decision)(
            [], decision.confidence, "routed search empty; global fallback", True
        )
        result = hybrid.search(store, queries, top_k=k, mode=mode, source_files=None)

    if parent_context and getattr(store, "parents", None) and result.get("rows"):
        expanded = expand_child_hits(
            store,
            result["rows"],
            result["scores"],
            max_parents=config.PARENT_MAX_COUNT,
            max_chars=config.PARENT_CONTEXT_MAX_CHARS,
        )
        result.update(expanded)

    total_ms = (time.perf_counter() - start_total) * 1000
    result["queries"] = queries
    result["timing"]["rewrite_ms"] = round(rewrite_ms, 2)
    result["timing"]["retrieval_ms"] = round(total_ms, 2)
    result["timing"]["routing_ms"] = round(route_ms, 2)
    result["routing"] = {
        "files": decision.files,
        "confidence": decision.confidence,
        "reason": decision.reason,
        "used_fallback": decision.used_fallback,
    }

    t = result["timing"]
    print(
        f"[RETRIEVAL:{mode}] queries={len(queries)} | rewrite {t['rewrite_ms']} ms | "
        f"embed {t['embedding_ms']} ms | dense {t['dense_ms']} ms | "
        f"bm25 {t['bm25_ms']} ms | results {len(result['rows'])} | total {t['retrieval_ms']} ms"
    )
    return result
