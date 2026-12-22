import pytest

from company_supportbot.retrieval.parent_expansion import expand_child_hits


class Store:
    texts = ["child one", "child two", "other child"]
    metadatas = [
        {"parent_id": "p1", "source": "a.pdf", "page": 1, "child_id": "c1"},
        {"parent_id": "p1", "source": "a.pdf", "page": 1, "child_id": "c2"},
        {"parent_id": "p2", "source": "b.pdf", "page": 3, "child_id": "c3"},
    ]
    parents = {
        "p1": {"text": "full page one", "source": "a.pdf", "page": 1},
        "p2": {"text": "full page two", "source": "b.pdf", "page": 3},
    }


def test_expansion_deduplicates_parents_and_keeps_best_child():
    result = expand_child_hits(Store(), [1, 0, 2], [0.9, 0.8, 0.7], max_parents=2, max_chars=100)
    assert result["parent_ids"] == ["p1", "p2"]
    assert result["selected_child_rows"] == [1, 2]
    assert result["context_documents"] == ["full page one", "full page two"]
    assert result["context_metadatas"][0]["matched_child_ids"] == ["c2", "c1"]


def test_expansion_rejects_missing_parent():
    Store.metadatas = [*Store.metadatas, {"parent_id": "missing"}]
    with pytest.raises(ValueError, match="missing parent"):
        expand_child_hits(Store(), [3], [1.0], max_parents=2, max_chars=100)
