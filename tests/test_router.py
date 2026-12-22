from company_supportbot.retrieval.catalog import CatalogEntry, CorpusCatalog
from company_supportbot.retrieval.router import route_query


def _catalog():
    return CorpusCatalog(
        [CatalogEntry("doc-1", "Agriculture Loan.pdf", "farm lending", ["Eligibility"], [])]
    )


def test_router_validates_selected_files_and_caps_result():
    decision = route_query(
        "What documents are required?",
        _catalog(),
        enabled=True,
        llm=lambda **_: {
            "files": ["Agriculture Loan.pdf", "missing.pdf"],
            "confidence": 0.95,
            "reason": "loan question",
        },
    )
    assert decision.files == ["Agriculture Loan.pdf"]
    assert not decision.used_fallback


def test_router_falls_back_on_low_confidence():
    decision = route_query(
        "What is this?",
        _catalog(),
        enabled=True,
        llm=lambda **_: {"files": ["Agriculture Loan.pdf"], "confidence": 0.1},
    )
    assert decision.files == []
    assert decision.used_fallback


def test_router_falls_back_when_disabled():
    decision = route_query("anything", _catalog(), enabled=False)
    assert decision.used_fallback
    assert decision.files == []


def test_router_accepts_file_retrieval_tool_call_and_catalog_aliases():
    catalog = CorpusCatalog(
        [CatalogEntry("doc-1", "Agriculture Loan.pdf", "farm lending", ["Eligibility"], ["farm lending"])]
    )
    decision = route_query(
        "What documents are required?",
        catalog,
        enabled=True,
        llm=lambda **_: {
            "tool_calls": [
                {
                    "function": {
                        "name": "file_retrieval",
                        "arguments": {
                            "files": ["farm lending"],
                            "confidence": 0.95,
                            "reason": "loan question",
                        },
                    }
                }
            ]
        },
    )
    assert decision.files == ["Agriculture Loan.pdf"]
    assert decision.confidence == 0.95
    assert not decision.used_fallback


def test_router_falls_back_for_malformed_or_wrong_tool_call():
    for payload in (
        {"tool_calls": [None]},
        {"tool_calls": [{"function": {"name": "other_tool", "arguments": {}}}]},
        {"tool_calls": [{"function": {"name": "file_retrieval", "arguments": "not-json"}}]},
        None,
    ):
        decision = route_query(
            "What documents are required?",
            _catalog(),
            enabled=True,
            llm=lambda **_: payload,
        )
        assert decision.files == []
        assert decision.used_fallback


def test_router_falls_back_for_non_finite_or_out_of_range_confidence():
    for confidence in (float("nan"), -0.1, 1.1):
        decision = route_query(
            "What documents are required?",
            _catalog(),
            enabled=True,
            llm=lambda **_: {
                "files": ["Agriculture Loan.pdf"],
                "confidence": confidence,
            },
        )
        assert decision.files == []
        assert decision.used_fallback
