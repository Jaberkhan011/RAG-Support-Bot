"""Hybrid retrieval: dense (pgvector) + sparse (BM25) fused with RRF."""

import time
from typing import Dict, List, Optional, Sequence, Tuple

import company_supportbot.config as config
import company_supportbot.models as models
from company_supportbot.retrieval.reranker import rerank

VALID_MODES = {"hybrid", "dense", "bm25", "cross_encoder"}


def rrf_fuse(
    rankings: Sequence[Sequence[int]],
    weights: Optional[Sequence[float]] = None,
    k: int = config.RRF_K,
) -> List[Tuple[int, float]]:
    """Weighted Reciprocal Rank Fusion.

    score(d) = sum_over_lists( weight / (k + rank) ), rank starting at 1.
    Returns [(doc, score)] best first. Ties break on first appearance.
    """
    if weights is None:
        weights = [1.0] * len(rankings)

    scores: Dict[int, float] = {}
    first_seen: Dict[int, int] = {}
    counter = 0
    for ranking, weight in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + weight / (k + rank)
            if doc not in first_seen:
                first_seen[doc] = counter
                counter += 1

    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def search(
    store,
    queries: List[str],
    top_k: int,
    mode: str = "hybrid",
    candidates: int = config.HYBRID_CANDIDATES,
    source_files: Optional[set[str]] = None,
) -> dict:
    """Retrieve for one or more queries (queries[0] is the user's original).

    Each query contributes a dense ranking and/or a BM25 ranking (depending on
    `mode`); all rankings are fused with RRF. Rewrites get a lower weight.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"retrieval must be one of {sorted(VALID_MODES)}")

    candidates = max(candidates, top_k)
    candidate_mode = "hybrid" if mode == "cross_encoder" else mode
    embedder = models.get_embedder()

    # ---- embed all queries in one batch --------------------------------
    t = time.perf_counter()
    query_vecs = embedder.encode(
        queries, normalize_embeddings=True, convert_to_numpy=True
    )
    embedding_ms = (time.perf_counter() - t) * 1000

    rankings: List[List[int]] = []
    weights: List[float] = []
    dense_ms = bm25_ms = 0.0
    orig_dense_rank: Dict[int, int] = {}
    orig_bm25_rank: Dict[int, int] = {}
    orig_dense_scores: Dict[int, float] = {}
    allowed_rows = store.allowed_rows(source_files) if source_files is not None else None

    for qi, query in enumerate(queries):
        weight = (
            config.ORIGINAL_QUERY_WEIGHT if qi == 0 else config.REWRITE_QUERY_WEIGHT
        )

        if candidate_mode in ("hybrid", "dense"):
            t = time.perf_counter()
            hits = store.dense_search(query_vecs[qi], candidates, allowed_rows=allowed_rows)
            dense_ms += (time.perf_counter() - t) * 1000
            rankings.append([row for row, _ in hits])
            weights.append(weight)
            if qi == 0:
                orig_dense_rank = {row: r for r, (row, _) in enumerate(hits, 1)}
                orig_dense_scores = {row: score for row, score in hits}

        if candidate_mode in ("hybrid", "bm25"):
            t = time.perf_counter()
            hits = store.bm25.search(query, candidates, allowed_rows=allowed_rows)
            bm25_ms += (time.perf_counter() - t) * 1000
            rankings.append([row for row, _ in hits])
            weights.append(weight)
            if qi == 0:
                orig_bm25_rank = {row: r for r, (row, _) in enumerate(hits, 1)}

    # ---- fuse -----------------------------------------------------------
    t = time.perf_counter()
    fused = rrf_fuse(rankings, weights)[:candidates]
    fusion_ms = (time.perf_counter() - t) * 1000

    cross_encoder_ms = 0.0
    if mode == "cross_encoder":
        t = time.perf_counter()
        reranked = rerank(store, queries[0], [row for row, _ in fused])[:top_k]
        cross_encoder_ms = (time.perf_counter() - t) * 1000
        selected = reranked
    else:
        selected = fused[:top_k]

    rows = [row for row, _ in selected]
    dense_scores = orig_dense_scores
    return {
        "rows": rows,
        "documents": [store.texts[r] for r in rows],
        "metadatas": [store.metadatas[r] for r in rows],
        "scores": [round(s, 5) for _, s in selected],
        # Cosine *distance* vs. the original query (kept for UI compatibility).
        "distances": [
            round(1.0 - dense_scores.get(r, store.similarity(query_vecs[0], r)), 4)
            for r in rows
        ],
        "dense_ranks": [orig_dense_rank.get(r) for r in rows],
        "bm25_ranks": [orig_bm25_rank.get(r) for r in rows],
        "timing": {
            "embedding_ms": round(embedding_ms, 2),
            "dense_ms": round(dense_ms, 2),
            "hnsw_ms": round(dense_ms, 2),  # backwards-compatible key
            "bm25_ms": round(bm25_ms, 2),
            "fusion_ms": round(fusion_ms, 2),
            "cross_encoder_ms": round(cross_encoder_ms, 2),
        },
    }
