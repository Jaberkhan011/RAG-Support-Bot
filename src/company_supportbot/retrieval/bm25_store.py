"""Sparse (BM25) index built on bm25s."""

import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)


class BM25Index:
    def __init__(self, texts: List[str]):
        import bm25s

        self._bm25s = bm25s
        self.n = len(texts)
        tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
        self.retriever = bm25s.BM25()
        self.retriever.index(tokens, show_progress=False)
        self.last_error: str | None = None

    def search(
        self, query: str, k: int, allowed_rows: set[int] | None = None
    ) -> List[Tuple[int, float]]:
        """Top-k (row, bm25_score), best first. Zero-score rows are dropped."""
        k = min(k, self.n)
        if k <= 0 or not query.strip():
            return []
        try:
            query_tokens = self._bm25s.tokenize(
                query, stopwords="en", show_progress=False
            )
            ids, scores = self.retriever.retrieve(
                query_tokens,
                k=self.n if allowed_rows is not None else k,
                show_progress=False,
            )
        except (ValueError, RuntimeError, KeyError, IndexError) as exc:
            self.last_error = str(exc)
            logger.warning("BM25 query failed; returning no keyword matches: %s", exc)
            return []
        return [
            (int(i), float(s))
            for i, s in zip(ids[0], scores[0])
            if float(s) > 0 and (allowed_rows is None or int(i) in allowed_rows)
        ][:k]
