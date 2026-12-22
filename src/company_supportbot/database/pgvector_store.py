"""PostgreSQL/pgvector corpus store."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import List, Tuple

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

import company_supportbot.config as config
from company_supportbot.database.connection import create_database_engine
from company_supportbot.database.models import (
    EMBEDDING_DIMENSION,
    Chunk,
    Corpus,
    DocumentRecord,
    ParentPassage,
)
from company_supportbot.retrieval.bm25_store import BM25Index
from company_supportbot.retrieval.catalog import CatalogEntry, CorpusCatalog


def corpus_id_for(name: str) -> str:
    source = f"{name.casefold()}:{config.CORPUS_DIR.resolve()}"
    return "corpus_" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:20]


def _insert_batches(
    session: Session, model, values: list[dict], batch_size: int = 400
) -> None:
    if not values:
        return
    statement = insert(model)
    for start in range(0, len(values), batch_size):
        session.execute(statement, values[start : start + batch_size])


class PgVectorStore:
    """Keep text/metadata for hybrid search in memory and query vectors in SQL."""

    def __init__(
        self,
        engine,
        *,
        corpus_id: str,
        name: str,
        rows: list[dict],
        parents: dict[str, dict],
        catalog: CorpusCatalog,
        documents: list[dict] | None = None,
        vectors: np.ndarray | None = None,
        fingerprint: str | None = None,
    ):
        self.engine = engine
        self.corpus_id = corpus_id
        self.name = name
        self.pdf = name
        self._ids = [row["id"] for row in rows]
        self.texts = [row["text"] for row in rows]
        self.metadatas = [row["metadata"] for row in rows]
        self.parents = parents
        self.catalog = catalog
        self.documents = documents or []
        self._vectors = vectors
        self.fingerprint = fingerprint
        self._id_to_row = {
            chunk_id: row for row, chunk_id in enumerate(self._ids)
        }
        self._bm25 = None

    @classmethod
    def load(cls, corpus_id: str, name: str) -> "PgVectorStore":
        engine = create_database_engine()
        try:
            with Session(engine) as session:
                corpus = session.get(Corpus, corpus_id)
                if corpus is None:
                    raise RuntimeError(
                        f"Corpus {name!r} is not present in PostgreSQL. Reindex it."
                    )
                if corpus.embedding_dimension != EMBEDDING_DIMENSION:
                    raise RuntimeError(
                        f"Corpus embedding dimension {corpus.embedding_dimension} "
                        f"does not match pgvector dimension {EMBEDDING_DIMENSION}."
                    )

                chunk_rows = session.execute(
                    select(
                        Chunk.id,
                        Chunk.text,
                        Chunk.metadata_json,
                        Chunk.corpus_row,
                        Chunk.document_id,
                    )
                    .where(Chunk.corpus_id == corpus_id)
                    .order_by(Chunk.corpus_row)
                ).all()
                document_rows = session.execute(
                    select(
                        DocumentRecord.id,
                        DocumentRecord.name,
                        DocumentRecord.source_path,
                        DocumentRecord.file_hash,
                        DocumentRecord.metadata_json,
                    ).where(DocumentRecord.corpus_id == corpus_id)
                ).all()
                parent_rows = session.execute(
                    select(
                        ParentPassage.id,
                        ParentPassage.text,
                        ParentPassage.page,
                        ParentPassage.metadata_json,
                    ).where(ParentPassage.id.like(f"{corpus_id}:%"))
                ).all()

                chunk_counts: dict[str, int] = {}
                for _, _, _, _, document_id in chunk_rows:
                    chunk_counts[document_id] = chunk_counts.get(document_id, 0) + 1

                documents = []
                for document_id, document_name, source_path, file_hash, metadata in document_rows:
                    source_document_id = str(
                        (metadata or {}).get("source_document_id") or ""
                    )
                    documents.append(
                        {
                            "id": source_document_id,
                            "name": document_name,
                            "file_path": source_path,
                            "chunks": chunk_counts.get(document_id, 0),
                            "file_size": (metadata or {}).get("file_size"),
                            "indexed_at": (metadata or {}).get("indexed_at"),
                            "file_hash": file_hash,
                            "collection": name,
                            "status": "indexed",
                        }
                    )

                parents = {}
                prefix = f"{corpus_id}:"
                for parent_id, text, page, metadata in parent_rows:
                    original_id = parent_id.removeprefix(prefix)
                    parents[original_id] = {
                        **(metadata or {}),
                        "page": page,
                        "text": text,
                    }

                catalog = CorpusCatalog(
                    CatalogEntry(**entry)
                    for entry in (corpus.catalog_json or [])
                )
                rows = [
                    {
                        "id": row.id,
                        "text": row.text,
                        "metadata": row.metadata_json or {},
                    }
                    for row in chunk_rows
                ]
                return cls(
                    engine,
                    corpus_id=corpus_id,
                    name=name,
                    rows=rows,
                    parents=parents,
                    catalog=catalog,
                    documents=documents,
                    fingerprint=corpus.fingerprint,
                )
        except Exception:
            engine.dispose()
            raise

    @classmethod
    def from_data(
        cls,
        *,
        embeddings: np.ndarray,
        texts: list[str],
        metadatas: list[dict],
        parents: dict[str, dict],
        catalog: CorpusCatalog,
        name: str,
    ) -> "PgVectorStore":
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape != (
            len(texts),
            EMBEDDING_DIMENSION,
        ):
            raise ValueError(
                f"Expected {len(texts)} embeddings of dimension "
                f"{EMBEDDING_DIMENSION}; found {vectors.shape}."
            )
        rows = [
            {
                "id": str(
                    metadata.get("child_id")
                    or f"{metadata.get('document_id')}:c{index}"
                ),
                "text": text,
                "metadata": metadata,
            }
            for index, (text, metadata) in enumerate(
                zip(texts, metadatas, strict=True)
            )
        ]
        return cls(
            None,
            corpus_id="",
            name=name,
            rows=rows,
            parents=parents,
            catalog=catalog,
            vectors=vectors,
        )

    @classmethod
    def build(
        cls,
        *,
        embeddings: np.ndarray,
        texts: list[str],
        metadatas: list[dict],
        parents: dict[str, dict],
        catalog: CorpusCatalog,
        documents: list[dict],
        fingerprint: str,
        name: str,
    ) -> "PgVectorStore":
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape != (
            len(texts),
            EMBEDDING_DIMENSION,
        ):
            raise ValueError(
                f"Expected {len(texts)} embeddings of dimension "
                f"{EMBEDDING_DIMENSION}; found {vectors.shape}."
            )

        corpus_id = corpus_id_for(name)
        engine = create_database_engine()
        try:
            with Session(engine) as session, session.begin():
                session.execute(delete(Corpus).where(Corpus.id == corpus_id))
                session.flush()
                session.add(
                    Corpus(
                        id=corpus_id,
                        name=name,
                        embedding_model=config.EMBEDDING_MODEL,
                        embedding_dimension=EMBEDDING_DIMENSION,
                        fingerprint=fingerprint,
                        catalog_json=[
                            asdict(entry) for entry in catalog.entries
                        ],
                    )
                )
                session.flush()

                document_by_id = {
                    str(document["id"]): document for document in documents
                }
                db_document_ids: dict[str, str] = {}
                document_rows = []
                for metadata in metadatas:
                    source_document_id = str(metadata.get("document_id") or "")
                    if not source_document_id:
                        raise ValueError("A chunk is missing document_id metadata.")
                    if source_document_id in db_document_ids:
                        continue
                    document = document_by_id.get(source_document_id, {})
                    db_document_id = f"{corpus_id}:{source_document_id}"
                    db_document_ids[source_document_id] = db_document_id
                    document_rows.append(
                        {
                            "id": db_document_id,
                            "corpus_id": corpus_id,
                            "name": str(
                                document.get("name")
                                or metadata.get("source")
                                or source_document_id
                            ),
                            "source_path": str(document.get("file_path") or ""),
                            "file_hash": document.get("file_hash"),
                            "metadata_json": {
                                "source_document_id": source_document_id,
                                "file_size": document.get("file_size"),
                                "indexed_at": document.get("indexed_at"),
                            },
                        }
                    )
                _insert_batches(session, DocumentRecord, document_rows)

                chunk_rows = []
                for corpus_row, (text, metadata, vector) in enumerate(
                    zip(texts, metadatas, vectors, strict=True)
                ):
                    source_document_id = str(metadata["document_id"])
                    source_chunk_id = str(
                        metadata.get("child_id")
                        or f"{source_document_id}:c"
                        f"{metadata.get('chunk_id', corpus_row)}"
                    )
                    chunk_rows.append(
                        {
                            "id": f"{corpus_id}:{source_chunk_id}",
                            "corpus_id": corpus_id,
                            "document_id": db_document_ids[source_document_id],
                            "corpus_row": corpus_row,
                            "page": (
                                int(metadata["page"])
                                if metadata.get("page") is not None
                                else None
                            ),
                            "ordinal": (
                                int(metadata["chunk_id"])
                                if metadata.get("chunk_id") is not None
                                else corpus_row
                            ),
                            "text": text,
                            "embedding": np.asarray(
                                vector, dtype=np.float32
                            ).tolist(),
                            "metadata_json": metadata,
                        }
                    )
                _insert_batches(session, Chunk, chunk_rows)

                parent_rows = []
                for source_parent_id, parent in parents.items():
                    source_document_id = str(parent.get("document_id") or "")
                    if source_document_id not in db_document_ids:
                        continue
                    parent_rows.append(
                        {
                            "id": f"{corpus_id}:{source_parent_id}",
                            "document_id": db_document_ids[source_document_id],
                            "page": (
                                int(parent["page"])
                                if parent.get("page") is not None
                                else None
                            ),
                            "text": str(parent.get("text") or ""),
                            "metadata_json": {
                                **{
                                    key: value
                                    for key, value in parent.items()
                                    if key != "text"
                                },
                                "corpus_id": corpus_id,
                            },
                        }
                    )
                _insert_batches(session, ParentPassage, parent_rows)

            engine.dispose()
            return cls.load(corpus_id, name)
        except Exception:
            engine.dispose()
            raise

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()

    def __len__(self) -> int:
        return self.count()

    def count(self) -> int:
        return len(self.texts)

    def embeddings(self) -> np.ndarray:
        if self._vectors is None:
            raise RuntimeError(
                "Embeddings are only available for an in-memory build."
            )
        return self._vectors

    def dense_search(
        self,
        query_vec: np.ndarray,
        k: int,
        allowed_rows: set[int] | None = None,
    ) -> List[Tuple[int, float]]:
        k = min(max(0, k), self.count())
        if not k:
            return []
        vector = np.asarray(query_vec, dtype=np.float32).reshape(-1).tolist()
        distance = Chunk.embedding.cosine_distance(vector).label(
            "cosine_distance"
        )
        statement = select(Chunk.id, distance).where(
            Chunk.corpus_id == self.corpus_id
        )
        if allowed_rows is not None:
            ids = [
                self._ids[row]
                for row in allowed_rows
                if 0 <= row < len(self._ids)
            ]
            if not ids:
                return []
            statement = statement.where(Chunk.id.in_(ids))
        statement = statement.order_by(distance).limit(k)
        with Session(self.engine) as session:
            return [
                (self._id_to_row[chunk_id], float(1.0 - cosine_distance))
                for chunk_id, cosine_distance in session.execute(statement)
            ]

    def allowed_rows(
        self, source_files: set[str] | None = None
    ) -> set[int] | None:
        if source_files is None:
            return None
        wanted = {name.casefold() for name in source_files}
        return {
            row
            for row, metadata in enumerate(self.metadatas)
            if str(metadata.get("source", "")).casefold() in wanted
        }

    def similarity(self, query_vec: np.ndarray, row: int) -> float:
        if row < 0 or row >= len(self._ids):
            return 0.0
        vector = np.asarray(query_vec, dtype=np.float32).reshape(-1).tolist()
        distance = Chunk.embedding.cosine_distance(vector)
        statement = select(distance).where(
            Chunk.id == self._ids[row],
            Chunk.corpus_id == self.corpus_id,
        )
        with Session(self.engine) as session:
            value = session.scalar(statement)
        return float(1.0 - value) if value is not None else 0.0

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25Index(self.texts)
        return self._bm25
