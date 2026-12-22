"""Retrieval-only evaluation against CSV supporting facts mapped to chunks."""

import json
import re
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Callable, Optional

import company_supportbot.config as config
from company_supportbot.evaluation.aggregate_results import write_results_aggregate
from company_supportbot.evaluation.retrieval_metrics import (
    aggregate_ranking_metrics,
    ranking_metrics,
)
from company_supportbot.retrieval.pipeline import retrieve_documents


def _run_single_retrieval_evaluation(
    store,
    eval_set: dict,
    top_k: int,
    retrieval_mode: str,
    rewrite: bool,
    route: bool = False,
    parent_context: bool = False,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    items = eval_set.get("items", [])
    if not items:
        raise ValueError("Retrieval evaluation requires a non-empty dataset.")
    print(
        f"[EVAL] Supporting facts: {eval_set.get('matched_fact_count', 0)} matched, "
        f"{eval_set.get('unmatched_fact_count', 0)} unmatched."
    )

    results = []
    for index, item in enumerate(items, start=1):
        if progress:
            progress(index - 1, len(items), "retrieving CSV queries")
        gold_rows = item.get("rows", [])
        retrieval = retrieve_documents(
            store,
            item["question"],
            k=top_k,
            mode=retrieval_mode,
            rewrite=rewrite,
            route=route,
            parent_context=parent_context,
        )
        metrics = ranking_metrics(
            retrieval["rows"],
            gold_rows,
            top_k,
            retrieval["timing"]["retrieval_ms"],
        )
        results.append(
            {
                "id": item.get("id", index),
                "enterprise_name": item.get("enterprise_name"),
                "query_type": item.get("query_type", "Unknown"),
                "question": item["question"],
                "gold_chunk_ids": item.get("chunk_ids", []),
                "gold_rows": gold_rows,
                "supporting_facts": item.get("supporting_facts", []),
                "unmatched_facts": item.get("unmatched_facts", []),
                "queries": retrieval["queries"],
                "retrieved": [
                    {
                        "rank": rank,
                        "row": row,
                        "chunk_id": metadata.get("chunk_id"),
                        "page": metadata.get("page"),
                        "source": metadata.get("source"),
                        "relevant": row in gold_rows,
                        "text": text,
                    }
                    for rank, (row, metadata, text) in enumerate(
                        zip(
                            retrieval["rows"],
                            retrieval["metadatas"],
                            retrieval["documents"],
                        ),
                        start=1,
                    )
                ],
                "latency_ms": metrics["latency_ms"],
                "metrics": metrics,
            }
        )
        if progress:
            progress(index, len(items), "retrieving CSV queries")

    by_type = defaultdict(list)
    for item in results:
        by_type[item["query_type"]].append(item["metrics"])

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        + "_"
        + uuid.uuid4().hex[:6]
    )
    return {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": eval_set.get("dataset_id", config.DATASET_ID),
        "csv_path": eval_set.get("csv_path"),
        "collection": config.CORPUS_NAME,
        "gold_mapping": {
            "supporting_facts": eval_set.get("supporting_fact_count", 0),
            "matched_facts": eval_set.get("matched_fact_count", 0),
            "unmatched_facts": eval_set.get("unmatched_fact_count", 0),
            "unmatched_details": eval_set.get("unmatched_facts", []),
        },
        "config": {
            "top_k": top_k,
            "retrieval": retrieval_mode,
            "rewrite": rewrite,
            "route": route,
            "parent_context": parent_context,
            "n_items": len(results),
        },
        "metrics": aggregate_ranking_metrics(
            [
                result["metrics"]
                for result in results
                if result.get("eligible_for_scoring", not result.get("unmatched_facts"))
            ]
        ),
        "by_query_type": {
            query_type: {
                "n_items": len(metrics),
                "metrics": aggregate_ranking_metrics(metrics),
            }
            for query_type, metrics in sorted(by_type.items())
        },
        "items": results,
    }


def run_retrieval_evaluation(
    store,
    eval_set: dict,
    top_k: int,
    retrieval_mode: str,
    rewrite: bool,
    route: bool = False,
    parent_context: bool = False,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """Run one mode, or a comparable BM25/dense/hybrid/RRF table."""
    if retrieval_mode == "corpus-catalog":
        result = _run_single_retrieval_evaluation(
            store,
            eval_set,
            top_k,
            "hybrid",
            rewrite,
            route=True,
            parent_context=parent_context,
            progress=progress,
        )
        result["config"]["retrieval"] = "corpus-catalog"
        return result
    if retrieval_mode != "all":
        return _run_single_retrieval_evaluation(
            store,
            eval_set,
            top_k,
            retrieval_mode,
            rewrite,
            route=route,
            parent_context=parent_context,
            progress=progress,
        )

    modes = ["bm25", "dense", "hybrid", "cross_encoder"]
    runs = {
        mode: _run_single_retrieval_evaluation(
            store,
            eval_set,
            top_k,
            mode,
            rewrite,
            route=route,
            parent_context=parent_context,
            progress=None,
        )
        for mode in modes
    }
    result = runs["hybrid"]
    result["config"]["retrieval"] = "all"
    result["config"]["comparison_modes"] = [
        "bm25", "dense", "hybrid (RRF)", "cross_encoder"
    ]
    result["metrics_by_mode"] = {
        "bm25": runs["bm25"]["metrics"],
        "dense": runs["dense"]["metrics"],
        "hybrid (RRF)": runs["hybrid"]["metrics"],
        "cross_encoder": runs["cross_encoder"]["metrics"],
    }
    result["by_query_type_by_mode"] = {
        mode: runs[mode].get("by_query_type", {}) for mode in modes
    }
    if progress:
        progress(len(eval_set.get("items", [])), len(eval_set.get("items", [])),
                 "comparison complete")
    return result


def save_retrieval_result(result: dict) -> None:
    path = config.RETRIEVAL_EVAL_DIR / f"{result['run_id']}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if not result["config"].get("route") and not result["config"].get("parent_context"):
        baseline = config.RETRIEVAL_BASELINE_DIR / "flat_child_baseline.json"
        if not baseline.exists():
            baseline.write_text(
                json.dumps(
                    {
                        "description": "First preserved non-parent flat child retrieval run.",
                        "run_id": result["run_id"],
                        "config": result["config"],
                        "metrics": result["metrics"],
                        "result_path": str(path),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
    write_results_aggregate(result)


def list_retrieval_history() -> list[dict]:
    history = []
    for path in sorted(
        config.RETRIEVAL_EVAL_DIR.glob("*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ):
        result = json.loads(path.read_text(encoding="utf-8"))
        history.append(
            {
                "run_id": result["run_id"],
                "created_at": result["created_at"],
                "dataset_id": result.get("dataset_id"),
                "config": result["config"],
                "metrics": result["metrics"],
                "by_query_type": result.get("by_query_type", {}),
                "gold_mapping": result.get("gold_mapping", {}),
            }
        )
    return history


def load_retrieval_result(run_id: str) -> Optional[dict]:
    if not re.fullmatch(r"\d{8}_\d{6}_\d{6}_[0-9a-f]{6}", run_id):
        return None
    path = config.RETRIEVAL_EVAL_DIR / f"{run_id}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
