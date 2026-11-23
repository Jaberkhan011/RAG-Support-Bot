"""Lazy MiniLM cross-encoder reranking for retrieved candidate passages."""

from typing import Any

import company_supportbot.config as config


_model: Any = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(config.CROSS_ENCODER_MODEL)
    return _model


def rerank(store, query: str, rows: list[int]) -> list[tuple[int, float]]:
    if not rows:
        return []
    model = get_model()
    pairs = [(query, store.texts[row]) for row in rows]
    scores = model.predict(pairs)
    ranked = [(row, float(score)) for row, score in zip(rows, scores)]
    return sorted(ranked, key=lambda item: item[1], reverse=True)
