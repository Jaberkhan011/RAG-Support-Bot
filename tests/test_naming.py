import unittest
from pathlib import Path

from company_supportbot import config


class NamingTests(unittest.TestCase):
    def test_known_corpus_directories_have_display_names(self):
        self.assertEqual(
            config.display_name_for_path(Path("data/evaluations/datasets/zx_bank_data")),
            "ZX Bank",
        )
        self.assertEqual(
            config.display_name_for_path(Path("data/evaluations/datasets/cloudway24_data")),
            "CloudWay-24",
        )

    def test_dataset_id_is_derived_from_corpus_name(self):
        self.assertEqual(config.dataset_id_for_name("ZX Bank"), "zx-bank-csv")


if __name__ == "__main__":
    unittest.main()
