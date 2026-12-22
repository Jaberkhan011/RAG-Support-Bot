from unittest.mock import patch

import numpy as np

from company_supportbot.retrieval.hybrid import search


class Store:
    texts = ["loan", "baggage"]
    metadatas = [{"source": "loan.pdf"}, {"source": "baggage.pdf"}]
    bm25 = None

    def allowed_rows(self, files):
        return {index for index, metadata in enumerate(self.metadatas) if metadata["source"] in files}

    def dense_search(self, vector, k, allowed_rows=None):
        return [(row, 1.0 - row * 0.1) for row in range(2) if allowed_rows is None or row in allowed_rows][:k]

    def similarity(self, vector, row):
        return 1.0


class Embedder:
    def encode(self, queries, **kwargs):
        return np.zeros((len(queries), 2), dtype=np.float32)


def test_search_applies_source_filter_to_dense_candidates():
    store = Store()
    with patch("company_supportbot.retrieval.hybrid.models.get_embedder", return_value=Embedder()):
        result = search(store, ["question"], top_k=2, mode="dense", source_files={"baggage.pdf"})
    assert result["rows"] == [1]
