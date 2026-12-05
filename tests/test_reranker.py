import unittest
from types import SimpleNamespace
from unittest.mock import patch

from company_supportbot.retrieval import reranker


class RerankerTests(unittest.TestCase):
    def test_rerank_orders_rows_by_cross_encoder_score(self):
        store = SimpleNamespace(texts=["low", "high", "middle"])
        model = SimpleNamespace(predict=lambda pairs: [0.1, 0.9, 0.4])

        with patch.object(reranker, "_model", model):
            result = reranker.rerank(store, "question", [0, 1, 2])

        self.assertEqual(result, [(1, 0.9), (2, 0.4), (0, 0.1)])

    def test_model_is_loaded_lazily_and_cached(self):
        reranker._model = None
        fake_model = SimpleNamespace(predict=lambda pairs: [0.5])
        with patch("sentence_transformers.CrossEncoder", return_value=fake_model) as factory:
            first = reranker.get_model()
            second = reranker.get_model()

        self.assertIs(first, second)
        factory.assert_called_once()


if __name__ == "__main__":
    unittest.main()
