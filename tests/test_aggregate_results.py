import csv
import tempfile
import unittest
from pathlib import Path

from company_supportbot.evaluation.aggregate_results import write_results_aggregate


def _item(enterprise, query_type, values):
    return {
        "enterprise_name": enterprise,
        "query_type": query_type,
        "metrics": {
            "recall_at_k": values[0],
            "recall_at_k_half": values[1],
            "precision_at_k": values[2],
            "precision_at_k_half": values[3],
            "mrr": values[4],
            "ndcg_at_k": values[5],
            "ndcg_at_k_half": values[6],
        },
    }


class AggregateResultsTests(unittest.TestCase):
    def test_writes_query_type_and_enterprise_aggregate_rows(self):
        values_a = (1.0, 0.5, 0.8, 0.4, 0.5, 0.9, 0.7)
        values_b = (0.5, 0.25, 0.6, 0.3, 0.25, 0.5, 0.35)
        result = {"items": [_item("ZX Bank", "Descriptive", values_a), _item("ZX Bank", "Descriptive", values_b)]}

        with tempfile.TemporaryDirectory() as temporary:
            path = write_results_aggregate(result, Path(temporary) / "results.csv")
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))

        self.assertEqual(path.name, "results.csv")
        self.assertEqual(rows[0]["Category"], "query_type")
        self.assertEqual(rows[0]["Name"], "Descriptive")
        self.assertEqual(rows[0]["Count"], "2")
        self.assertEqual(rows[0]["Avg Recall@k"], "0.7500")
        self.assertEqual(rows[1]["Category"], "enterprise")
        self.assertEqual(rows[1]["Name"], "ZX Bank")
        self.assertEqual(rows[1]["Avg NDCG@k/2"], "0.5250")


if __name__ == "__main__":
    unittest.main()
