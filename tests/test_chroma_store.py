import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from company_supportbot.retrieval.chroma_store import ChromaStore


class _FakeCollection:
    def __init__(self, has_stale_state):
        self.rows = ["stale"] if has_stale_state else []

    def count(self):
        return len(self.rows)

    def add(self, ids, embeddings, documents, metadatas):
        self.rows.extend(documents)


class _FakeChroma:
    def __init__(self, collection_name, persist_directory, **kwargs):
        self._collection = _FakeCollection(
            (Path(persist_directory) / "stale.marker").exists()
        )


class ChromaStoreBuildTests(unittest.TestCase):
    def test_build_replaces_stale_persisted_collection(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "stale.marker").write_text("stale", encoding="utf-8")

            with patch("langchain_chroma.Chroma", _FakeChroma):
                store = ChromaStore.build(
                    np.zeros((2, 3), dtype=np.float32),
                    ["new one", "new two"],
                    [{"source": "one"}, {"source": "two"}],
                    directory,
                )

            self.assertEqual(store.count(), 2)
            self.assertFalse((directory / "stale.marker").exists())


if __name__ == "__main__":
    unittest.main()
