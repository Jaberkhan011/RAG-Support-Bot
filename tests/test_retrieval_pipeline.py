from unittest.mock import patch

from company_supportbot.retrieval.pipeline import retrieve_documents
from company_supportbot.retrieval.router import RoutingDecision


class Store:
    catalog = object()
    parents = {}


def test_pipeline_uses_routed_files_and_keeps_flat_fields():
    raw = {
        "rows": [0],
        "documents": ["child"],
        "metadatas": [{"source": "loan.pdf", "chunk_id": 1}],
        "scores": [0.4],
        "distances": [0.6],
        "dense_ranks": [1],
        "bm25_ranks": [1],
        "timing": {"embedding_ms": 1, "dense_ms": 1, "bm25_ms": 1},
    }
    with patch(
        "company_supportbot.retrieval.pipeline.route_query",
        return_value=RoutingDecision(["loan.pdf"], 0.9, "loan", False),
    ), patch("company_supportbot.retrieval.pipeline.hybrid.search", return_value=raw) as search:
        result = retrieve_documents(Store(), "loan question", rewrite=False, route=True)
    search.assert_called_once()
    assert search.call_args.kwargs["source_files"] == {"loan.pdf"}
    assert result["rows"] == [0]
    assert result["routing"]["files"] == ["loan.pdf"]
