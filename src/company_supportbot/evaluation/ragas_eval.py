"""Run the RAG pipeline over the eval set and score it with RAGAS.

RAGAS needs a *judge* LLM. By default that is the same local Qwen model used
for generation; a small local model is a noisy judge (it sometimes fails to emit the
JSON RAGAS expects, giving NaN scores). Set judge="google" for more reliable
scores. NaNs are reported as null and excluded from means.

Written against the ragas >= 0.2 API (EvaluationDataset / LangchainLLMWrapper).
"""

import json
import math
import time
from datetime import datetime, timezone
from typing import Callable, List, Optional

import company_supportbot.config as config
import company_supportbot.models as models
from company_supportbot.generation.prompts import RAG_SYSTEM_PROMPT
from company_supportbot.generation.service import (
    build_context,
    create_groq_model,
    generate,
)
from company_supportbot.retrieval.pipeline import retrieve_documents

_INPUT_COLUMNS = {
    "user_input",
    "retrieved_contexts",
    "response",
    "reference",
    "reference_contexts",
    "retrieved_context_ids",
    "reference_context_ids",
    "multi_responses",
    "rubric",
    "query_type",
}


def _num(value):
    """float, or None for NaN/inf/non-numeric (keeps the result valid JSON)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def _build_judge(judge: str, api_key: Optional[str]):
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    embeddings = LangchainEmbeddingsWrapper(models.get_langchain_embedder())

    if judge == "google":
        import os

        from langchain_google_genai import ChatGoogleGenerativeAI

        key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Google API key is required for judge='google'.")
        llm = ChatGoogleGenerativeAI(
            model=config.GOOGLE_MODEL, google_api_key=key, temperature=0, n=1
        )
        # Gemini permits only one candidate. RAGAS may request multiple
        # completions internally; make the wrapper issue separate single-
        # completion calls instead of sending candidate_count > 1.
        return LangchainLLMWrapper(llm, bypass_n=True), embeddings

    if judge in {"groq", "groq_qwen"}:
        model = config.GROQ_QWEN_MODEL if judge == "groq_qwen" else config.GROQ_MODEL
        model_kwargs = {"model": model} if judge == "groq_qwen" else {}
        return (
            LangchainLLMWrapper(
                create_groq_model(
                    api_key,
                    max_tokens=config.EVAL_JUDGE_MAX_NEW_TOKENS,
                    **model_kwargs,
                ),
                bypass_n=True,
            ),
            embeddings,
        )

    from langchain_core.language_models.llms import LLM

    from company_supportbot.generation.local_llm import generate_chat

    class LocalQwenLLM(LLM):
        @property
        def _llm_type(self) -> str:
            return "local-qwen"

        def _call(self, prompt, stop=None, run_manager=None, **kwargs) -> str:
            text, _ = generate_chat(
                [{"role": "user", "content": prompt}],
                max_new_tokens=config.EVAL_JUDGE_MAX_NEW_TOKENS,
            )
            return text

    return LangchainLLMWrapper(LocalQwenLLM(), bypass_n=True), embeddings


def run_evaluation(
    store,
    eval_set: dict,
    top_k: int = config.TOP_K,
    retrieval_mode: str = "hybrid",
    rewrite: bool = config.REWRITE_ENABLED,
    provider: str = "local",
    judge: str = "local",
    api_key: Optional[str] = None,
    judge_api_key: Optional[str] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    source_items: list[dict] = eval_set["items"]
    limit = max(1, config.EVAL_RAGAS_QUERY_LIMIT)
    if len(source_items) <= limit:
        items = source_items
    else:
        # Deterministic evenly-spaced sampling keeps the run representative
        # without paying the cost of judging the whole CSV.
        indices = [round(index * (len(source_items) - 1) / (limit - 1))
                    for index in range(limit)]
        items = [source_items[index] for index in indices]
    total = len(items)
    started = time.perf_counter()

    # ---- 1. run the RAG pipeline on every question ----------------------
    rows, per_item = [], []
    for n, item in enumerate(items, start=1):
        if progress:
            progress(n - 1, total, "answering questions")

        retrieval = retrieve_documents(
            store, item["question"], k=top_k, mode=retrieval_mode, rewrite=rewrite
        )
        context = build_context(retrieval["documents"], retrieval["metadatas"])
        answer, _ = generate(
            provider, item["question"], RAG_SYSTEM_PROMPT, context, api_key
        )

        per_item.append(
            {
                "id": item["id"],
                "query_type": item.get("query_type", "Unknown"),
                "question": item["question"],
                "answer": answer,
                "queries": retrieval["queries"],
                "retrieved_chunk_ids": [
                    m.get("chunk_id") for m in retrieval["metadatas"]
                ],
                "gold_chunk_ids": item["chunk_ids"],
            }
        )
        rows.append(
            {
                "user_input": item["question"],
                "retrieved_contexts": retrieval["documents"],
                "retrieved_context_ids": retrieval["rows"],
                "reference_context_ids": item["rows"],
                "response": answer,
                "reference_contexts": item.get("reference_contexts", []),
            }
        )

    # ---- 2. RAGAS ---------------------------------------------------------
    if progress:
        progress(0, total, "scoring with RAGAS")

    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.metrics import (
        Faithfulness,
        IDBasedContextPrecision,
        IDBasedContextRecall,
        ResponseRelevancy,
    )

    effective_judge_key = judge_api_key
    if effective_judge_key is None and (provider == judge or provider == "local"):
        effective_judge_key = api_key
    llm, embeddings = _build_judge(judge, effective_judge_key)
    ragas_metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        IDBasedContextPrecision(),
        IDBasedContextRecall(),
    ]
    result = evaluate(
        EvaluationDataset.from_list(rows),
        metrics=ragas_metrics,
        llm=llm,
        embeddings=embeddings,
        # local model: 1 at a time
        run_config=RunConfig(timeout=600, max_workers=1),
        show_progress=False,
    )

    df = result.to_pandas()
    metric_cols = [c for c in df.columns if c not in _INPUT_COLUMNS]

    ragas_means = {}
    for col in metric_cols:
        values = [v for v in (_num(x) for x in df[col].tolist()) if v is not None]
        ragas_means[col] = round(sum(values) / len(values), 4) if values else None

    for i, entry in enumerate(per_item):
        entry["ragas"] = {col: _num(df[col].iloc[i]) for col in metric_cols}

    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - started, 1),
        "pdf": config.CORPUS_NAME,
        "config": {
            "dataset_id": eval_set.get("dataset_id", config.DATASET_ID),
            "top_k": top_k,
            "retrieval": retrieval_mode,
            "rewrite": rewrite,
            "answer_provider": provider,
            "judge": judge,
            "answer_model": {
                "local": config.MODEL_NAME,
                "google": config.GOOGLE_MODEL,
                "groq": config.GROQ_MODEL,
                "groq_qwen": config.GROQ_QWEN_MODEL,
            }[provider],
            "embedding_model": config.EMBEDDING_MODEL,
            "n_items": total,
            "source_query_count": len(source_items),
            "query_limit": limit,
        },
        "gold_mapping": {
            "supporting_facts": eval_set.get("supporting_fact_count", 0),
            "matched_facts": eval_set.get("matched_fact_count", 0),
            "unmatched_facts": eval_set.get("unmatched_fact_count", 0),
            "unmatched_details": eval_set.get("unmatched_facts", []),
        },
        "ragas": ragas_means,
        "items": per_item,
    }
    return output


def save_results(results: dict) -> None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    results["run_id"] = run_id
    text = json.dumps(results, ensure_ascii=False, indent=2)
    config.EVAL_RESULTS_PATH.write_text(text, encoding="utf-8")
    (config.EVAL_DIR / f"results_{run_id}.json").write_text(text, encoding="utf-8")


def load_results() -> Optional[dict]:
    if not config.EVAL_RESULTS_PATH.exists():
        return None
    return json.loads(config.EVAL_RESULTS_PATH.read_text(encoding="utf-8"))


def list_result_history() -> list[dict]:
    history = []
    for path in sorted(
        config.EVAL_DIR.glob("results_*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ):
        result = json.loads(path.read_text(encoding="utf-8"))
        history.append(
            {
                "run_id": result.get("run_id", path.stem.removeprefix("results_")),
                "created_at": result.get("created_at"),
                "config": result.get("config", {}),
                "ragas": result.get("ragas", {}),
            }
        )
    return history


def load_result_history(run_id: str) -> Optional[dict]:
    import re

    if not re.fullmatch(r"\d{8}_\d{6}(?:_\d{6})?", run_id):
        return None
    path = config.EVAL_DIR / f"results_{run_id}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
