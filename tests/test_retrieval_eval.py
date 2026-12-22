import unittest
from unittest.mock import patch

from company_supportbot.evaluation import retrieval_eval
from company_supportbot.evaluation.retrieval_eval import run_retrieval_evaluation


class RetrievalEvaluationTests(unittest.TestCase):
    def test_all_mode_includes_cross_encoder_comparison(self):
        metric = {
            "recall_at_k": 0.5,
            "recall_at_k_half": 0.25,
            "precision_at_k": 0.5,
            "precision_at_k_half": 0.5,
            "mrr": 0.5,
            "ndcg_at_k": 0.5,
            "ndcg_at_k_half": 0.5,
            "latency_ms": 1.0,
        }
        run = {"metrics": metric, "by_query_type": {}, "items": [], "config": {}}
        with patch(
            "company_supportbot.evaluation.retrieval_eval._run_single_retrieval_evaluation",
            return_value=run,
        ) as single:
            result = retrieval_eval.run_retrieval_evaluation(
                object(), {}, top_k=4, retrieval_mode="all", rewrite=False
            )

        self.assertEqual(single.call_count, 4)
        self.assertIn("cross_encoder", result["metrics_by_mode"])
        self.assertIn("cross_encoder", result["by_query_type_by_mode"])

    def test_includes_unmatched_queries_and_aggregates_by_query_type(self):
        eval_set = {
            "dataset_id": "zx-bank-csv",
            "matched_fact_count": 1,
            "unmatched_fact_count": 1,
            "supporting_fact_count": 2,
            "unmatched_facts": [{"query_id": 2, "text": "Missing fact"}],
            "items": [
                {
                    "id": 1,
                    "question": "Question with a matching fact?",
                    "query_type": "Procedural",
                    "rows": [0],
                    "chunk_ids": [5],
                },
                {
                    "id": 2,
                    "question": "Question with no matched fact?",
                    "query_type": "Temporal",
                    "rows": [],
                    "chunk_ids": [],
                    "unmatched_facts": [{"text": "Missing fact"}],
                },
            ],
        }
        retrieved = {
            "rows": [0],
            "metadatas": [{"chunk_id": 5, "source": "Guide.pdf", "page": 1}],
            "documents": ["A matching passage."],
            "queries": ["question"],
            "timing": {"retrieval_ms": 4.0},
        }

        with patch(
            "company_supportbot.evaluation.retrieval_eval.retrieve_documents",
            return_value=retrieved,
        ):
            result = run_retrieval_evaluation(
                object(),
                eval_set,
                top_k=1,
                retrieval_mode="hybrid",
                rewrite=False,
            )

        self.assertEqual(len(result["items"]), 2)
        self.assertEqual(result["items"][1]["query_type"], "Temporal")
        self.assertEqual(result["items"][1]["metrics"]["recall_at_k"], 0.0)
        self.assertEqual(result["metrics"]["recall_at_k"], 1.0)
        self.assertEqual(result["by_query_type"]["Procedural"]["n_items"], 1)
        self.assertEqual(result["by_query_type"]["Temporal"]["metrics"]["mrr"], 0.0)
        self.assertEqual(result["gold_mapping"]["unmatched_facts"], 1)

    def test_corpus_catalog_forces_hybrid_routed_retrieval(self):
        eval_set = {
            "dataset_id": "catalog-csv",
            "matched_fact_count": 1,
            "unmatched_fact_count": 0,
            "supporting_fact_count": 1,
            "items": [
                {
                    "id": 1,
                    "question": "Which document applies?",
                    "query_type": "Lookup",
                    "rows": [0],
                    "chunk_ids": [5],
                }
            ],
        }
        retrieved = {
            "rows": [0],
            "metadatas": [{"chunk_id": 5, "source": "Guide.pdf", "page": 1}],
            "documents": ["A matching passage."],
            "queries": ["Which document applies?"],
            "timing": {"retrieval_ms": 4.0},
        }

        with patch(
            "company_supportbot.evaluation.retrieval_eval.retrieve_documents",
            return_value=retrieved,
        ) as retrieve:
            result = run_retrieval_evaluation(
                object(),
                eval_set,
                top_k=1,
                retrieval_mode="corpus-catalog",
                rewrite=False,
                route=False,
            )

        assert retrieve.call_args.kwargs["mode"] == "hybrid"
        assert retrieve.call_args.kwargs["route"] is True
        assert result["config"]["retrieval"] == "corpus-catalog"
        assert result["config"]["route"] is True


if __name__ == "__main__":
    unittest.main()
