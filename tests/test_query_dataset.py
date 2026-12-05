import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import company_supportbot.config as config
from company_supportbot.evaluation import query_dataset
from company_supportbot.state import state


class GoldFactMatchingTests(unittest.TestCase):
    def test_fuzzy_match_handles_small_wording_changes(self):
        matched, method = query_dataset._chunk_match(
            "eligible passengers may claim a refund before departure",
            "eligible passenger may claim a refund before departing.",
            0.85,
        )

        self.assertTrue(matched)
        self.assertEqual(method, "fuzzy")

    def test_normalizes_quotes_dashes_and_pdf_markdown_stems(self):
        store = SimpleNamespace(
            texts=['The policy states “non-refundable” fares cannot be changed.'],
            metadatas=[
                {"source": "Fare Rules.pdf", "chunk_id": 7, "page": 2}
            ],
        )

        match = query_dataset._map_fact(
            store,
            {
                "filename": "Fare Rules.md",
                "text": 'The policy states "non–refundable" fares cannot be changed.',
            },
        )

        self.assertTrue(match["matched"])
        self.assertEqual(match["rows"], [0])
        self.assertEqual(match["chunk_ids"], [7])
        self.assertEqual(match["match_methods"], ["contains"])

    def test_filename_stem_narrows_candidates_and_no_match_is_retained(self):
        store = SimpleNamespace(
            texts=[
                "The student discount is available during the academic year.",
                "The armed forces discount is not combinable with promotional offers.",
            ],
            metadatas=[
                {"source": "Student Offers.pdf", "chunk_id": 0},
                {"source": "Armed Forces Discount Program.pdf", "chunk_id": 0},
            ],
        )

        result = query_dataset._map_fact(
            store,
            {
                "filename": "Armed Forces Discount Program.md",
                "text": "The discount is not combinable with promotional offers.",
            },
        )
        self.assertTrue(result["matched"])
        self.assertEqual(result["rows"], [1])
        self.assertEqual(result["match_methods"], ["token_overlap"])

        unmatched = query_dataset._map_fact(
            store, {"filename": "Unknown.md", "text": "No related passage exists."}
        )
        self.assertFalse(unmatched["matched"])
        self.assertEqual(unmatched["rows"], [])

    def test_csv_rows_and_unmatched_facts_are_cached(self):
        store = SimpleNamespace(
            texts=["Armed forces members receive a discount on base fare only."],
            metadatas=[
                {"source": "Armed Forces Discount Program.pdf", "chunk_id": 2}
            ],
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path = root / "queries.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=[
                        "Enterprise Name",
                        "Query Type",
                        "Query",
                        "Supporting Facts",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "Enterprise Name": "CloudWay 24",
                        "Query Type": "Procedural",
                        "Query": "How does the discount apply?",
                        "Supporting Facts": json.dumps(
                            [
                                {
                                    "filename": "Armed Forces Discount Program.md",
                                    "text": "Armed forces members receive a discount on base fare only.",
                                }
                            ]
                        ),
                    }
                )
                writer.writerow(
                    {
                        "Enterprise Name": "CloudWay 24",
                        "Query Type": "Temporal",
                        "Query": "When does the unrelated benefit expire?",
                        "Supporting Facts": json.dumps(
                            [
                                {
                                    "filename": "Unknown.md",
                                    "text": "This passage is intentionally unmatched.",
                                }
                            ]
                        ),
                    }
                )

            with (
                patch.object(config, "EVAL_QUERIES_CSV", csv_path),
                patch.object(config, "GOLD_MAPPING_PATH", root / "gold.json"),
                patch.object(config, "EVAL_GOLD_MATCH_THRESHOLD", 0.65),
                patch.object(state, "corpus_fingerprint", "fixture-corpus"),
            ):
                dataset = query_dataset.load_eval_set(store)
                self.assertEqual(dataset["query_count"], 2)
                self.assertEqual(dataset["matched_fact_count"], 1)
                self.assertEqual(dataset["unmatched_fact_count"], 1)
                self.assertEqual(dataset["items"][0]["rows"], [0])
                self.assertEqual(dataset["items"][1]["rows"], [])
                self.assertTrue(config.GOLD_MAPPING_PATH.is_file())

                with patch.object(
                    query_dataset, "_map_fact", side_effect=AssertionError("cache miss")
                ):
                    cached = query_dataset.load_eval_set(store)
                self.assertEqual(cached["items"], dataset["items"])


if __name__ == "__main__":
    unittest.main()
