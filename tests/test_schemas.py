import pytest
from pydantic import ValidationError

from company_supportbot.schemas import ChatRequest, RunRetrievalEvalRequest


def test_chat_request_rejects_empty_question():
    with pytest.raises(ValidationError):
        ChatRequest(question="")


def test_chat_request_enforces_top_k_and_provider():
    with pytest.raises(ValidationError):
        ChatRequest(question="hello", top_k=1000)

    with pytest.raises(ValidationError):
        ChatRequest(question="hello", provider="unknown")


def test_retrieval_eval_rejects_invalid_top_k():
    with pytest.raises(ValidationError):
        RunRetrievalEvalRequest(top_k=0)


def test_retrieval_eval_accepts_corpus_catalog_strategy():
    request = RunRetrievalEvalRequest(retrieval="corpus-catalog")
    assert request.retrieval == "corpus-catalog"
