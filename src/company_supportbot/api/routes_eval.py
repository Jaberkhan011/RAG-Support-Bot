"""Independent retrieval-only and RAGAS evaluation endpoints."""

from fastapi import APIRouter, HTTPException

import company_supportbot.config as config
from company_supportbot.evaluation import jobs
from company_supportbot.evaluation.query_dataset import load_eval_set
from company_supportbot.evaluation.ragas_eval import (
    list_result_history,
    load_result_history,
    load_results,
    run_evaluation,
    save_results,
)
from company_supportbot.evaluation.retrieval_eval import (
    list_retrieval_history,
    load_retrieval_result,
    run_retrieval_evaluation,
    save_retrieval_result,
)
from company_supportbot.retrieval.hybrid import VALID_MODES
from company_supportbot.schemas import RunEvalRequest, RunRetrievalEvalRequest
from company_supportbot.state import state

router = APIRouter(prefix="/api/eval", tags=["evaluation"])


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


@router.post("/run")
def run(request: RunEvalRequest):
    store = _require_store()
    eval_set = _require_eval_set()
    if request.retrieval not in VALID_MODES:
        raise HTTPException(
            status_code=400, detail=f"retrieval must be one of {sorted(VALID_MODES)}"
        )
    providers = {"local", "google", "groq", "groq_qwen"}
    if request.provider not in providers or request.judge not in providers:
        raise HTTPException(
            status_code=400,
            detail=(
                "provider and judge must be 'local', 'google', 'groq' or "
                "'groq_qwen'."
            ),
        )

    def job(progress):
        results = run_evaluation(
            store,
            eval_set,
            top_k=max(1, min(request.top_k, config.MAX_TOP_K)),
            retrieval_mode=request.retrieval,
            rewrite=request.rewrite,
            provider=request.provider,
            judge=request.judge,
            api_key=request.api_key,
            judge_api_key=request.judge_api_key,
            progress=progress,
        )
        save_results(results)

    try:
        jobs.start("run", job)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"started": True, "n_items": len(eval_set["items"])}


@router.post("/retrieval/run")
def run_retrieval(request: RunRetrievalEvalRequest):
    store = _require_store()
    eval_set = _require_eval_set()
    if request.retrieval not in {*VALID_MODES, "all"}:
        raise HTTPException(
            status_code=400,
            detail=f"retrieval must be one of {sorted((*VALID_MODES, 'all'))}",
        )
    top_k = max(1, min(request.top_k, config.MAX_TOP_K))

    def job(progress):
        result = run_retrieval_evaluation(
            store,
            eval_set,
            top_k=top_k,
            retrieval_mode=request.retrieval,
            rewrite=request.rewrite,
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


@router.get("/results")
def get_results():
    results = load_results()
    if not results:
        raise HTTPException(status_code=404, detail="No evaluation results yet.")
    return results


@router.get("/history")
def history():
    return {"runs": list_result_history()}


@router.get("/history/{run_id}")
def history_item(run_id: str):
    result = load_result_history(run_id)
    if not result:
        raise HTTPException(status_code=404, detail="RAGAS run not found.")
    return result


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
