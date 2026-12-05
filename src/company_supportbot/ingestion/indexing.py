"""PDF -> semantic chunks -> embeddings -> Chroma store; plus startup loading."""

import faulthandler
import hashlib
import json
import shutil
import time
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np

import company_supportbot.config as config
import company_supportbot.models as models
from company_supportbot.retrieval.chroma_store import ChromaStore

_reindex_lock = threading.RLock()

# ----------------------------------------------------------------------
# PDF -> chunks
# ----------------------------------------------------------------------


def extract_pages(pdf_path: Path) -> List[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"text": text.strip(), "page": page_number})
    return pages


def semantic_chunk_pages(
    pages: List[dict], source: str
) -> Tuple[List[str], List[dict]]:
    """Chunk page by page so every chunk has a known page number."""
    from langchain_core.documents import Document
    from langchain_experimental.text_splitter import SemanticChunker

    chunker = SemanticChunker(
        embeddings=models.get_langchain_embedder(),
        breakpoint_threshold_type=config.SEMANTIC_BREAKPOINT_TYPE,
        breakpoint_threshold_amount=config.SEMANTIC_BREAKPOINT_THRESHOLD,
    )

    texts, metadatas = [], []
    chunk_id = 0
    for page in pages:
        doc = Document(
            page_content=page["text"],
            metadata={"source": source, "page": page["page"]},
        )
        for chunk in chunker.split_documents([doc]):
            text = chunk.page_content.strip()
            if not text:
                continue
            texts.append(text)
            metadatas.append(
                {
                    "source": source,
                    "page": page["page"],
                    "chunk_id": chunk_id,
                    "chunking": "semantic",
                }
            )
            chunk_id += 1
    return texts, metadatas


# ----------------------------------------------------------------------
# PDF -> Chroma
# ----------------------------------------------------------------------


def build_vector_db(
    pdf_path: Path, index_dir: Path | None = None
) -> Tuple[ChromaStore, str]:
    """Build and save the Chroma + BM25 database from a PDF."""

    total_start = time.perf_counter()

    # Enable Python-level fault diagnostics.

    faulthandler.enable()

    print("\n" + "=" * 60, flush=True)

    print("[DB BUILD] Starting database construction", flush=True)

    print(f"[DB BUILD] PDF: {pdf_path}", flush=True)

    print("=" * 60, flush=True)

    # --------------------------------------------------

    # 1. Load embedding model

    # --------------------------------------------------

    start = time.perf_counter()

    print("[MODEL] Loading embedding model...", flush=True)

    models.load_embedding_only()

    embedder = models.get_embedder()

    print(
        f"[MODEL] Embedding model ready in {time.perf_counter() - start:.2f}s",
        flush=True,
    )

    # --------------------------------------------------

    # 2. Prepare index directory

    # --------------------------------------------------

    build_id = uuid.uuid4().hex[:10]
    index_dir = index_dir or config.VECTOR_DB_ROOT / f"chroma_{build_id}"

    print(f"[DB BUILD] Index directory: {index_dir}", flush=True)

    # --------------------------------------------------

    # 3. Extract PDF pages

    # --------------------------------------------------

    start = time.perf_counter()

    print("[PDF] Extracting pages...", flush=True)

    pages = extract_pages(pdf_path)

    print(
        f"[PDF] {len(pages)} pages extracted in {time.perf_counter() - start:.2f}s",
        flush=True,
    )

    if not pages:
        raise ValueError("No extractable text was found in the PDF.")

    # --------------------------------------------------

    # 4. Semantic chunking

    # --------------------------------------------------

    start = time.perf_counter()

    print("[CHUNKING] Starting semantic chunking...", flush=True)

    texts, metadatas = semantic_chunk_pages(pages, pdf_path.name)

    print(
        f"[CHUNKING] {len(texts)} chunks generated in "
        f"{time.perf_counter() - start:.2f}s",
        flush=True,
    )

    if not texts:
        raise ValueError("No chunks were created from the PDF.")

    if len(texts) != len(metadatas):
        raise ValueError(
            f"Chunk/metadata mismatch: "
            f"{len(texts)} chunks vs {len(metadatas)} metadata entries."
        )

    # Remove empty or whitespace-only chunks while keeping

    # their metadata aligned.

    valid_pairs = [
        (text, metadata)
        for text, metadata in zip(texts, metadatas)
        if isinstance(text, str) and text.strip()
    ]

    texts = [text for text, _ in valid_pairs]

    metadatas = [metadata for _, metadata in valid_pairs]

    if not texts:
        raise ValueError("No non-empty text chunks remain.")

    print(
        f"[CHUNKS] Count={len(texts)}, "
        f"min={min(map(len, texts))}, "
        f"max={max(map(len, texts))}, "
        f"avg={sum(map(len, texts)) / len(texts):.1f} chars",
        flush=True,
    )

    # --------------------------------------------------

    # 5. Generate embeddings

    # --------------------------------------------------

    start = time.perf_counter()

    print("[EMBEDDING] Generating vectors...", flush=True)

    embeddings = embedder.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    print(
        f"[EMBEDDING] Completed in {time.perf_counter() - start:.2f}s",
        flush=True,
    )

    # --------------------------------------------------

    # 6. Validate embedding array

    # --------------------------------------------------

    print("[VALIDATION] Checking embedding array...", flush=True)

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings; got shape {embeddings.shape}")

    if embeddings.shape[0] != len(texts):
        raise ValueError(
            f"Embedding count mismatch: "
            f"{embeddings.shape[0]} vectors for {len(texts)} chunks."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding array contains NaN or infinity.")

    embeddings = np.ascontiguousarray(embeddings)

    print(
        f"[VALIDATION] Shape={embeddings.shape}, "
        f"dtype={embeddings.dtype}, "
        f"contiguous={embeddings.flags.c_contiguous}",
        flush=True,
    )

    # --------------------------------------------------

    # 7. Build Chroma store

    # --------------------------------------------------

    print("[CHROMA] Starting ChromaStore.build()...", flush=True)

    start = time.perf_counter()

    store = ChromaStore.build(
        embeddings,
        texts,
        metadatas,
        index_dir,
        name=f"pdf_rag_{build_id}",
        pdf=pdf_path.name,
    )

    print(
        f"[CHROMA] ChromaStore.build() completed in {time.perf_counter() - start:.2f}s",
        flush=True,
    )

    # --------------------------------------------------

    # 8. Save index

    # --------------------------------------------------

    print("[SAVE] Chroma persistence completed", flush=True)

    # 9. Report completion

    # --------------------------------------------------

    print(
        f"[TOTAL DB BUILD] {time.perf_counter() - total_start:.2f}s",
        flush=True,
    )

    print(f"[DB BUILD] Index saved at: {index_dir}", flush=True)

    return store, str(index_dir)


# ----------------------------------------------------------------------
# Startup
# ----------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def corpus_document_id(pdf_path: Path) -> str:
    relative = pdf_path.resolve().relative_to(config.CORPUS_DIR.resolve())
    return "corpus_" + hashlib.sha256(relative.as_posix().encode()).hexdigest()[:12]


def load_corpus(rebuild_ids: set[str] | None = None) -> ChromaStore:
    with _reindex_lock:
        return _load_corpus(rebuild_ids)


def _replace_directory(source: Path, destination: Path) -> None:
    backup = destination.with_name(destination.name + ".previous")
    if backup.exists():
        shutil.rmtree(backup)
    if destination.exists():
        destination.rename(backup)
    try:
        source.rename(destination)
    except Exception:
        if backup.exists() and not destination.exists():
            backup.rename(destination)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def _load_corpus(rebuild_ids: set[str] | None = None) -> ChromaStore:
    """Load unchanged per-PDF indexes, rebuild changed files, and join the corpus."""
    from company_supportbot.state import set_corpus

    if not config.CORPUS_DIR.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {config.CORPUS_DIR}")
    pdf_paths = sorted(
        (
            path
            for path in config.CORPUS_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.relative_to(config.CORPUS_DIR).as_posix().casefold(),
    )
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in corpus: {config.CORPUS_DIR}")

    # Initialize the embedding runtime before loading persisted collections.
    models.get_embedder()

    stores = []
    documents = []
    corpus_digest = hashlib.sha256()
    rebuild_ids = rebuild_ids or set()
    for pdf_path in pdf_paths:
        relative = pdf_path.resolve().relative_to(config.CORPUS_DIR.resolve())
        document_id = corpus_document_id(pdf_path)
        index_dir = config.VECTOR_DB_ROOT / document_id
        file_hash = _file_sha256(pdf_path)
        corpus_digest.update(relative.as_posix().encode())
        corpus_digest.update(file_hash.encode())

        manifest_path = index_dir / "corpus_document.json"
        manifest = {}
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        index_signature = [
            config.EMBEDDING_MODEL,
            config.SEMANTIC_BREAKPOINT_TYPE,
            config.SEMANTIC_BREAKPOINT_THRESHOLD,
        ]
        reusable = (
            document_id not in rebuild_ids
            and manifest.get("file_hash") == file_hash
            and manifest.get("relative_path") == relative.as_posix()
            and manifest.get("index_signature") == index_signature
            and ChromaStore.exists(index_dir)
        )
        if reusable:
            store = ChromaStore.load(index_dir)
            print(f"[CORPUS] Reused {relative}")
        else:
            temporary_dir = index_dir.with_name(index_dir.name + ".tmp-" + uuid.uuid4().hex[:8])
            if temporary_dir.exists():
                shutil.rmtree(temporary_dir)
            store, _ = build_vector_db(pdf_path, index_dir=temporary_dir)
            manifest = {
                "file_hash": file_hash,
                "relative_path": relative.as_posix(),
                "file_name": pdf_path.name,
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "index_signature": index_signature,
            }
            (temporary_dir / "corpus_document.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            _replace_directory(temporary_dir, index_dir)
            print(f"[CORPUS] Indexed {relative}")
        stores.append(store)
        documents.append(
            {
                "id": document_id,
                "name": pdf_path.name,
                "file_path": str(pdf_path.resolve()),
                "chunks": store.count(),
                "file_size": pdf_path.stat().st_size,
                "indexed_at": manifest.get("indexed_at"),
                "collection": config.CORPUS_NAME,
                "status": "indexed",
            }
        )

    texts, metadatas, vectors = [], [], []
    for store in stores:
        texts.extend(store.texts)
        metadatas.extend(store.metadatas)
        vectors.extend(store.embeddings())

    combined_dir = config.VECTOR_DB_ROOT / "chroma_combined"
    corpus_signature = [
        config.EMBEDDING_MODEL,
        config.SEMANTIC_BREAKPOINT_TYPE,
        config.SEMANTIC_BREAKPOINT_THRESHOLD,
    ]
    corpus_fingerprint = corpus_digest.hexdigest() + "-" + hashlib.sha256(
        json.dumps(corpus_signature, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    manifest_path = combined_dir / "corpus_combined.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if (
        not rebuild_ids
        and manifest.get("fingerprint") == corpus_fingerprint
        and ChromaStore.exists(combined_dir)
    ):
        combined = ChromaStore.load(combined_dir)
        print("[CORPUS] Reused combined index")
    else:
        temporary_dir = combined_dir.with_name(combined_dir.name + ".tmp-" + uuid.uuid4().hex[:8])
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        combined = ChromaStore.build(
            np.asarray(vectors, dtype=np.float32),
            texts,
            metadatas,
            temporary_dir,
            name=config.CORPUS_NAME,
            pdf=config.CORPUS_NAME,
        )
        print("[BM25] Building corpus keyword index...", flush=True)
        _ = combined.bm25
        (temporary_dir / "corpus_combined.json").write_text(
            json.dumps({"fingerprint": corpus_fingerprint}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _replace_directory(temporary_dir, combined_dir)
    set_corpus(combined, documents, corpus_fingerprint)
    print(
        f"[CORPUS] {config.CORPUS_NAME} ready: {len(documents)} documents, "
        f"{combined.count()} chunks"
    )
    return combined
