"""PDF ingestion and pgvector corpus loading."""

import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

import company_supportbot.config as config
import company_supportbot.models as models
from company_supportbot.database.pgvector_store import (
    PgVectorStore,
    corpus_id_for,
)
from company_supportbot.retrieval.catalog import (
    CatalogEntry,
    CorpusCatalog,
    extract_headers,
    generate_catalog_entry,
)

_reindex_lock = threading.RLock()


def extract_pages(pdf_path: Path) -> List[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"text": text.strip(), "page": page_number})
    return pages


def recursive_chunk_pages(
    pages: List[dict], source: str, document_id: str = "document"
) -> Tuple[List[str], List[dict]]:
    """Split each page recursively while preserving its page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
        keep_separator=False,
    )
    texts, metadatas = [], []
    chunk_id = 0
    for page in pages:
        for text in splitter.split_text(page["text"]):
            text = text.strip()
            if not text:
                continue
            texts.append(text)
            metadatas.append(
                {
                    "source": source,
                    "page": page["page"],
                    "chunk_id": chunk_id,
                    "child_id": (
                        f"{document_id}:p{page['page']}:c{chunk_id}"
                    ),
                    "parent_id": f"{document_id}:p{page['page']}",
                    "document_id": document_id,
                    "chunking": "recursive",
                }
            )
            chunk_id += 1
    return texts, metadatas


def build_parent_records(
    pages: List[dict], source: str, document_id: str
) -> dict[str, dict]:
    return {
        f"{document_id}:p{page['page']}": {
            "text": page["text"],
            "source": source,
            "page": page["page"],
            "document_id": document_id,
        }
        for page in pages
    }


def build_vector_db(pdf_path: Path) -> PgVectorStore:
    """Build an in-memory pgvector store for one PDF."""
    start = time.perf_counter()
    models.load_embedding_only()
    embedder = models.get_embedder()
    pages = extract_pages(pdf_path)
    if not pages:
        raise ValueError("No extractable text was found in the PDF.")

    document_id = corpus_document_id(pdf_path)
    texts, metadatas = recursive_chunk_pages(
        pages, pdf_path.name, document_id
    )
    if not texts:
        raise ValueError("No chunks were created from the PDF.")

    embeddings = np.asarray(
        embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ),
        dtype=np.float32,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
        raise ValueError(
            f"Embedding count mismatch: {embeddings.shape} for {len(texts)} chunks."
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding array contains NaN or infinity.")

    full_text = "\n\n".join(page["text"] for page in pages)
    catalog_entry = generate_catalog_entry(
        document_id,
        pdf_path.name,
        full_text,
        extract_headers(full_text),
    )
    store = PgVectorStore.from_data(
        embeddings=embeddings,
        texts=texts,
        metadatas=metadatas,
        parents=build_parent_records(pages, pdf_path.name, document_id),
        catalog=CorpusCatalog([catalog_entry]),
        name=pdf_path.name,
    )
    print(
        f"[PDF] Indexed {pdf_path.name}: {len(texts)} chunks "
        f"in {time.perf_counter() - start:.2f}s",
        flush=True,
    )
    return store


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def corpus_document_id(pdf_path: Path) -> str:
    relative = pdf_path.resolve().relative_to(config.CORPUS_DIR.resolve())
    return "corpus_" + hashlib.sha256(
        relative.as_posix().encode()
    ).hexdigest()[:12]


def _corpus_fingerprint(
    pdf_paths: list[Path], file_hashes: dict[Path, str]
) -> str:
    digest = hashlib.sha256()
    for pdf_path in pdf_paths:
        relative = pdf_path.resolve().relative_to(config.CORPUS_DIR.resolve())
        digest.update(relative.as_posix().encode())
        digest.update(file_hashes[pdf_path].encode())
    signature = [
        config.EMBEDDING_MODEL,
        config.CHUNK_SIZE,
        config.CHUNK_OVERLAP,
        config.INDEX_HIERARCHY_VERSION,
    ]
    return (
        digest.hexdigest()
        + "-"
        + hashlib.sha256(
            json.dumps(signature, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    )


def load_corpus(rebuild_ids: set[str] | None = None) -> PgVectorStore:
    """Load the current pgvector corpus or rebuild it from PDF files."""
    with _reindex_lock:
        if not config.CORPUS_DIR.is_dir():
            raise FileNotFoundError(
                f"Corpus directory does not exist: {config.CORPUS_DIR}"
            )
        pdf_paths = sorted(
            (
                path
                for path in config.CORPUS_DIR.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            ),
            key=lambda path: path.relative_to(
                config.CORPUS_DIR
            ).as_posix().casefold(),
        )
        if not pdf_paths:
            raise FileNotFoundError(
                f"No PDF files found in corpus: {config.CORPUS_DIR}"
            )

        file_hashes = {path: _file_sha256(path) for path in pdf_paths}
        fingerprint = _corpus_fingerprint(pdf_paths, file_hashes)
        corpus_id = corpus_id_for(config.CORPUS_NAME)

        if not rebuild_ids:
            try:
                existing = PgVectorStore.load(corpus_id, config.CORPUS_NAME)
                if existing.fingerprint == fingerprint:
                    from company_supportbot.state import set_corpus

                    set_corpus(
                        existing,
                        existing.documents,
                        fingerprint,
                    )
                    print(
                        f"[CORPUS] Reused pgvector corpus "
                        f"{config.CORPUS_NAME}",
                        flush=True,
                    )
                    return existing
                existing.close()
            except RuntimeError:
                pass

        stores = []
        documents = []
        for pdf_path in pdf_paths:
            document_id = corpus_document_id(pdf_path)
            store = build_vector_db(pdf_path)
            stores.append(store)
            documents.append(
                {
                    "id": document_id,
                    "name": pdf_path.name,
                    "file_path": str(pdf_path.resolve()),
                    "file_hash": file_hashes[pdf_path],
                    "chunks": store.count(),
                    "file_size": pdf_path.stat().st_size,
                    "indexed_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        texts, metadatas, vectors = [], [], []
        parents = {}
        catalog_entries: list[CatalogEntry] = []
        for store in stores:
            texts.extend(store.texts)
            metadatas.extend(store.metadatas)
            vectors.extend(store.embeddings())
            parents.update(store.parents)
            catalog_entries.extend(store.catalog.entries)

        store = PgVectorStore.build(
            embeddings=np.asarray(vectors, dtype=np.float32),
            texts=texts,
            metadatas=metadatas,
            parents=parents,
            catalog=CorpusCatalog(catalog_entries),
            documents=documents,
            fingerprint=fingerprint,
            name=config.CORPUS_NAME,
        )
        from company_supportbot.state import set_corpus

        set_corpus(store, store.documents, fingerprint)
        print(
            f"[CORPUS] {config.CORPUS_NAME} ready: "
            f"{len(documents)} documents, {store.count()} chunks",
            flush=True,
        )
        return store
