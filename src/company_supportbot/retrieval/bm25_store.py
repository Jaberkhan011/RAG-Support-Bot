"""Sparse (BM25) index built on bm25s."""

from typing import List, Tuple


class BM25Index:
    def __init__(self, texts: List[str]):
        import bm25s

        self._bm25s = bm25s
        self.n = len(texts)
        tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
        self.retriever = bm25s.BM25()
        self.retriever.index(tokens, show_progress=False)

    def search(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Top-k (row, bm25_score), best first. Zero-score rows are dropped."""
        k = min(k, self.n)
        if k <= 0 or not query.strip():
            return []
        try:
            query_tokens = self._bm25s.tokenize(
                query, stopwords="en", show_progress=False
            )
            ids, scores = self.retriever.retrieve(
                query_tokens, k=k, show_progress=False
            )
        except Exception as exc:  # e.g. query made only of stop-words/unknown terms
            print(f"[BM25] search skipped: {exc}")
            return []
        return [
            (int(i), float(s)) for i, s in zip(ids[0], scores[0]) if float(s) > 0
        ]
