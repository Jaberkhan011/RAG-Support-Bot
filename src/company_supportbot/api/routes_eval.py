"""Retrieval-only evaluation endpoints."""

from fastapi import APIRouter, Depends, HTTPException

import company_supportbot.config as config
from company_supportbot.evaluation import jobs
from company_supportbot.evaluation.query_dataset import load_eval_set
from company_supportbot.evaluation.retrieval_eval import (
    list_retrieval_history,
    load_retrieval_result,
    run_retrieval_evaluation,
    save_retrieval_result,
)
from company_supportbot.retrieval.hybrid import VALID_MODES
from company_supportbot.schemas import RunRetrievalEvalRequest
from company_supportbot.state import state
from company_supportbot.api.auth import require_admin_access

router = APIRouter(
    prefix="/api/eval",
    tags=["evaluation"],
    dependencies=[Depends(require_admin_access)],
)


def _require_store():
    if state.store is None:
        raise HTTPException(status_code=503, detail="The fixed corpus is not loaded.")
    return state.store


def _require_eval_set() -> dict:
    try:
        eval_set = load_eval_set()
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if not eval_set.get("items"):
        raise HTTPException(status_code=404, detail="The evaluation CSV is empty.")
    return eval_set


@router.post("/retrieval/run")
def run_retrieval(request: RunRetrievalEvalRequest):
    store = _require_store()
    eval_set = _require_eval_set()
    valid_retrievals = {*VALID_MODES, "all", "corpus-catalog"}
    if request.retrieval not in valid_retrievals:
        raise HTTPException(
            status_code=400,
            detail=f"retrieval must be one of {sorted(valid_retrievals)}",
        )
    top_k = max(1, min(request.top_k, config.MAX_TOP_K))

    def job(progress):
        result = run_retrieval_evaluation(
            store,
            eval_set,
            top_k=top_k,
            retrieval_mode=request.retrieval,
            rewrite=request.rewrite,
            route=request.route,
            parent_context=request.parent_context,
            progress=progress,
        )
        save_retrieval_result(result)

    try:
        jobs.start("retrieval", job)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "started": True,
        "dataset_id": eval_set["dataset_id"],
        "n_items": len(eval_set["items"]),
        "unmatched_supporting_facts": eval_set["unmatched_fact_count"],
    }


@router.get("/status")
def status():
    return jobs.snapshot()


@router.get("/set")
def get_set():
    return _require_eval_set()


@router.get("/retrieval/history")
def retrieval_history():
    return {"runs": list_retrieval_history()}


@router.get("/retrieval/history/{run_id}")
def retrieval_history_item(run_id: str):
    result = load_retrieval_result(run_id)
    if not result:
        raise HTTPException(
            status_code=404, detail="Retrieval evaluation run not found."
        )
    return result
