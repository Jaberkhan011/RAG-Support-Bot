import unittest

from company_supportbot.evaluation.retrieval_metrics import (
    aggregate_ranking_metrics,
    ranking_metrics,
)


class RetrievalMetricsTests(unittest.TestCase):
    def test_ranking_metrics_include_k_and_k_half(self):
        metrics = ranking_metrics([0, 2, 1, 3], [0, 2, 3], 4, 12.0)

        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertEqual(metrics["precision_at_k"], 0.75)
        self.assertAlmostEqual(metrics["recall_at_k_half"], 2 / 3)
        self.assertEqual(metrics["precision_at_k_half"], 1.0)
        self.assertEqual(metrics["ndcg_at_k_half"], 1.0)

    def test_k_half_is_at_least_one(self):
        metrics = ranking_metrics([0], [0], 1, 1.0)

        self.assertEqual(metrics["recall_at_k_half"], 1.0)
        self.assertEqual(metrics["precision_at_k_half"], 1.0)
        self.assertEqual(metrics["ndcg_at_k_half"], 1.0)

    def test_aggregate_includes_cutoff_metrics(self):
        metrics = ranking_metrics([0, 1], [0], 2, 2.0)
        aggregate = aggregate_ranking_metrics([metrics])

        self.assertEqual(aggregate["recall_at_k_half"], 1.0)
        self.assertEqual(aggregate["precision_at_k_half"], 1.0)
        self.assertIn("ndcg_at_k_half", aggregate)


if __name__ == "__main__":
    unittest.main()
