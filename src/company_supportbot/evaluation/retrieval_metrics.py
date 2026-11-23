"""Cheap, LLM-free retrieval metrics against the known source chunk pairs."""

import math
from typing import Dict, List


def pair_retrieval_metrics(retrieved_rows: List[int], gold_rows: List[int]) -> Dict:
    """Both chunks of the source pair are 'gold'.

    hit_any   : at least one gold chunk retrieved
    hit_both  : both gold chunks retrieved
    mrr       : 1 / rank of the first gold chunk (0 if none)
    """
    ranks = [retrieved_rows.index(g) + 1 for g in gold_rows if g in retrieved_rows]
    return {
        "hit_any": bool(ranks),
        "hit_both": len(ranks) == len(gold_rows),
        "first_gold_rank": min(ranks) if ranks else None,
        "mrr": 1.0 / min(ranks) if ranks else 0.0,
    }


def aggregate(per_item: List[Dict]) -> Dict:
    n = len(per_item) or 1
    return {
        "hit_any": round(sum(m["hit_any"] for m in per_item) / n, 4),
        "hit_both": round(sum(m["hit_both"] for m in per_item) / n, 4),
        "mrr": round(sum(m["mrr"] for m in per_item) / n, 4),
    }


def ranking_metrics(
    retrieved_rows: List[int], gold_rows: List[int], k: int, latency_ms: float
) -> Dict:
    """Compute binary-relevance ranking metrics from the dataset's gold rows."""
    k = max(1, k)
    k_half = max(1, k // 2)
    gold = set(gold_rows)
    if not gold:
        return {
            "recall_at_k": 0.0,
            "recall_at_k_half": 0.0,
            "precision_at_k": 0.0,
            "precision_at_k_half": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "ndcg_at_k_half": 0.0,
            "latency_ms": latency_ms,
        }

    def at_cutoff(cutoff: int) -> tuple[float, float, float]:
        ranked = retrieved_rows[:cutoff]
        relevant_ranks = [
            rank for rank, row in enumerate(ranked, start=1) if row in gold
        ]
        hits = len(relevant_ranks)
        dcg = sum(1 / math.log2(rank + 1) for rank in relevant_ranks)
        ideal_hits = min(len(gold), cutoff)
        idcg = sum(
            1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1)
        )
        return hits / len(gold), hits / cutoff, dcg / idcg if idcg else 0.0

    recall_at_k, precision_at_k, ndcg_at_k = at_cutoff(k)
    recall_at_k_half, precision_at_k_half, ndcg_at_k_half = at_cutoff(k_half)
    ranked = retrieved_rows[:k]
    relevant_ranks = [rank for rank, row in enumerate(ranked, start=1) if row in gold]

    return {
        "recall_at_k": recall_at_k,
        "recall_at_k_half": recall_at_k_half,
        "precision_at_k": precision_at_k,
        "precision_at_k_half": precision_at_k_half,
        "mrr": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        "ndcg_at_k": ndcg_at_k,
        "ndcg_at_k_half": ndcg_at_k_half,
        "latency_ms": latency_ms,
    }


def aggregate_ranking_metrics(per_item: List[Dict]) -> Dict:
    if not per_item:
        raise ValueError("Cannot aggregate retrieval metrics for an empty dataset.")
    keys = (
        "recall_at_k",
        "recall_at_k_half",
        "precision_at_k",
        "precision_at_k_half",
        "mrr",
        "ndcg_at_k",
        "ndcg_at_k_half",
        "latency_ms",
    )
    return {
        key: round(sum(item[key] for item in per_item) / len(per_item), 4)
        for key in keys
    }
