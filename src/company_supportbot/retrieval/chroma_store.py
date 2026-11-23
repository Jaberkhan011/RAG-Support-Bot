"""Persistent Chroma vector store with a BM25 companion index."""

import json
import shutil
from pathlib import Path
from typing import List, Tuple

import numpy as np

import company_supportbot.config as config


CHUNKS_FILE = "store.json"


class ChromaStore:
    def __init__(self, vectorstore, texts: List[str], metadatas: List[dict],
                 name: str = "", pdf: str = ""):
        self.vectorstore = vectorstore
        self.texts = list(texts)
        self.metadatas = [metadata or {} for metadata in metadatas]
        self.name = name
        self.pdf = pdf
        self._bm25 = None
        if len(self.texts) != self.vectorstore._collection.count():
            raise ValueError("Chroma/text count mismatch")

    @classmethod
    def build(cls, embeddings: np.ndarray, texts: List[str], metadatas: List[dict],
              directory: Path, name: str = "", pdf: str = "") -> "ChromaStore":
        from langchain_chroma import Chroma

        directory = Path(directory)
        # A rebuild must start from an empty Chroma persistence directory.
        # Reusing the fixed collection name in a partial/stale directory can
        # append rows from the previous build and make its count disagree with
        # the current texts and metadata.
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        collection_name = config.CHROMA_COLLECTION
        vectorstore = Chroma(
            collection_name=collection_name,
            persist_directory=str(directory),
            embedding_function=None,
            collection_metadata={"hnsw:space": "cosine"},
        )
        vectorstore._collection.add(
            ids=[str(index) for index in range(len(texts))],
            embeddings=np.asarray(embeddings, dtype=np.float32).tolist(),
            documents=list(texts),
            metadatas=list(metadatas),
        )
        store = cls(vectorstore, texts, metadatas, name=name, pdf=pdf)
        store.save_metadata(directory)
        return store

    @classmethod
    def load(cls, directory: Path) -> "ChromaStore":
        from langchain_chroma import Chroma

        directory = Path(directory)
        data = json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
        vectorstore = Chroma(
            collection_name=config.CHROMA_COLLECTION,
            persist_directory=str(directory),
            embedding_function=None,
        )
        return cls(vectorstore, data["texts"], data["metadatas"],
                   name=data.get("name", ""), pdf=data.get("pdf", ""))

    def save_metadata(self, directory: Path) -> None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / CHUNKS_FILE).write_text(
            json.dumps({"name": self.name, "pdf": self.pdf,
                        "texts": self.texts, "metadatas": self.metadatas},
                       ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def exists(directory: Path) -> bool:
        directory = Path(directory)
        return (directory / CHUNKS_FILE).is_file() and (directory / "chroma.sqlite3").is_file()

    def __len__(self) -> int:
        return self.count()

    def count(self) -> int:
        return len(self.texts)

    def dense_search(self, query_vec: np.ndarray, k: int) -> List[Tuple[int, float]]:
        k = min(max(0, k), self.count())
        if not k:
            return []
        result = self.vectorstore._collection.query(
            query_embeddings=np.asarray(query_vec, dtype=np.float32).reshape(1, -1).tolist(),
            n_results=k,
            include=["distances"],
        )
        return [(int(row), float(1.0 - distance))
                for row, distance in zip(result["ids"][0], result["distances"][0])]

    def similarity(self, query_vec: np.ndarray, row: int) -> float:
        result = self.vectorstore._collection.get(
            ids=[str(row)], include=["embeddings"]
        )
        vectors = result.get("embeddings")
        if vectors is None or len(vectors) == 0:
            return 0.0
        query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        stored = np.asarray(vectors[0], dtype=np.float32)
        query /= max(float(np.linalg.norm(query)), 1e-12)
        stored /= max(float(np.linalg.norm(stored)), 1e-12)
        return float(np.dot(query, stored))

    @property
    def bm25(self):
        if self._bm25 is None:
            from company_supportbot.retrieval.bm25_store import BM25Index
            self._bm25 = BM25Index(self.texts)
        return self._bm25

    def embeddings(self) -> np.ndarray:
        data = self.vectorstore._collection.get(
            ids=[str(index) for index in range(self.count())], include=["embeddings"]
        )
        return np.asarray(data["embeddings"], dtype=np.float32)
