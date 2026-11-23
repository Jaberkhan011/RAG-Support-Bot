"""Retrieval pipeline: query rewrite -> hybrid search -> result dict."""

import time

import company_supportbot.config as config
import company_supportbot.retrieval.hybrid as hybrid
from company_supportbot.retrieval.query_rewriter import rewrite_query


def retrieve_documents(
    store,
    query: str,
    k: int = config.TOP_K,
    mode: str = "hybrid",
    rewrite: bool = config.REWRITE_ENABLED,
) -> dict:
    if store is None:
        raise RuntimeError("The fixed corpus is not loaded.")

    k = max(1, min(k, config.MAX_TOP_K))
    start_total = time.perf_counter()

    rewrites, rewrite_ms = ([], 0.0)
    if rewrite:
        rewrites, rewrite_ms = rewrite_query(query)

    queries = [query] + rewrites
    result = hybrid.search(store, queries, top_k=k, mode=mode)

    total_ms = (time.perf_counter() - start_total) * 1000
    result["queries"] = queries
    result["timing"]["rewrite_ms"] = round(rewrite_ms, 2)
    result["timing"]["retrieval_ms"] = round(total_ms, 2)

    t = result["timing"]
    print(
        f"[RETRIEVAL:{mode}] queries={len(queries)} | rewrite {t['rewrite_ms']} ms | "
        f"embed {t['embedding_ms']} ms | dense {t['dense_ms']} ms | "
        f"bm25 {t['bm25_ms']} ms | results {len(result['rows'])} | total {t['retrieval_ms']} ms"
    )
    return result
