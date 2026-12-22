"""Opt-in full-corpus comparison of semantic and recursive chunking."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

import company_supportbot.config as config
from company_supportbot import models
from company_supportbot.evaluation.query_dataset import load_eval_set
from company_supportbot.evaluation.retrieval_eval import run_retrieval_evaluation
from company_supportbot.ingestion.indexing import (
    build_parent_records,
    corpus_document_id,
    extract_pages,
    recursive_chunk_pages,
)
from company_supportbot.retrieval.bm25_store import BM25Index
from company_supportbot.retrieval.catalog import (
    CorpusCatalog,
    extract_headers,
    generate_catalog_entry,
)
from company_supportbot.state import state


class InMemoryStore:
    def __init__(
        self,
        *,
        embeddings: np.ndarray,
        texts: list[str],
        metadatas: list[dict],
        parents: dict[str, dict],
        catalog: CorpusCatalog,
        name: str,
    ):
        self.embeddings = embeddings
        self.texts = texts
        self.metadatas = metadatas
        self.parents = parents
        self.catalog = catalog
        self.name = name
        self.pdf = name
        self._bm25 = None

    def count(self) -> int:
        return len(self.texts)

    def allowed_rows(self, source_files: set[str] | None = None) -> set[int] | None:
        if source_files is None:
            return None
        wanted = {name.casefold() for name in source_files}
        return {
            row
            for row, metadata in enumerate(self.metadatas)
            if str(metadata.get("source", "")).casefold() in wanted
        }

    def dense_search(
        self,
        query_vec: np.ndarray,
        k: int,
        allowed_rows: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        rows = (
            range(len(self.texts))
            if allowed_rows is None
            else sorted(allowed_rows)
        )
        ranked = sorted(
            (
                (row, float(self.embeddings[row] @ query_vec))
                for row in rows
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:k]

    def similarity(self, query_vec: np.ndarray, row: int) -> float:
        return float(self.embeddings[row] @ query_vec)

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25Index(self.texts)
        return self._bm25


def build_comparison_store(chunker) -> InMemoryStore:
    pdf_paths = sorted(
        (
            path
            for path in config.CORPUS_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.relative_to(config.CORPUS_DIR).as_posix().casefold(),
    )
    if not pdf_paths:
        raise RuntimeError(f"No PDFs found in {config.CORPUS_DIR}")

    texts, metadatas = [], []
    parents = {}
    catalog_entries = []
    for pdf_path in pdf_paths:
        pages = extract_pages(pdf_path)
        document_id = corpus_document_id(pdf_path)
        page_texts, page_metadatas = chunker(
            pages, pdf_path.name, document_id
        )
        texts.extend(page_texts)
        metadatas.extend(page_metadatas)
        parents.update(build_parent_records(pages, pdf_path.name, document_id))
        full_text = "\n\n".join(page["text"] for page in pages)
        catalog_entries.append(
            generate_catalog_entry(
                document_id,
                pdf_path.name,
                full_text,
                extract_headers(full_text),
            )
        )

    embedder = models.get_embedder()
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
    return InMemoryStore(
        embeddings=embeddings,
        texts=texts,
        metadatas=metadatas,
        parents=parents,
        catalog=CorpusCatalog(catalog_entries),
        name=config.CORPUS_NAME,
    )


def _fingerprint(strategy: str) -> str:
    digest = hashlib.sha256()
    digest.update(config.CORPUS_DIR.resolve().as_posix().encode())
    digest.update(strategy.encode())
    return digest.hexdigest()


def _write_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_recursive_chunk_pages_preserve_page_metadata(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 24)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 4)
    texts, metadatas = recursive_chunk_pages(
        [{"text": "alpha beta gamma delta epsilon zeta eta theta", "page": 7}],
        "Guide.pdf",
        "document-1",
    )

    assert texts
    assert all(len(text) <= 24 for text in texts)
    assert all(metadata["page"] == 7 for metadata in metadatas)
    assert all(metadata["chunking"] == "recursive" for metadata in metadatas)
    assert all(
        metadata["child_id"].startswith("document-1:p7:c")
        for metadata in metadatas
    )


@pytest.mark.skipif(
    os.getenv("RUN_CHUNKING_COMPARISON") != "1",
    reason="Set RUN_CHUNKING_COMPARISON=1 to run the full corpus benchmark.",
)
def test_recursive_character_chunking_vs_saved_semantic(monkeypatch):
    output_dir = config.DATA_DIR / "evaluations" / "chunking_comparison"
    with config.EVAL_QUERIES_CSV.open(
        encoding="utf-8-sig", newline=""
    ) as source:
        csv_query_count = sum(1 for _ in csv.DictReader(source))

    semantic_path = (
        config.DATA_DIR
        / "evaluations"
        / "retrieval_runs"
        / "20261208_141704_124648_3c0492.json"
    )
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    assert semantic["config"]["retrieval"] == "all"
    assert semantic["config"]["rewrite"] is False
    assert semantic["config"]["top_k"] == 10
    assert semantic["config"]["n_items"] == csv_query_count
    _write_json(output_dir / "semantic.json", semantic)

    store = build_comparison_store(recursive_chunk_pages)
    state.store = store
    state.corpus_fingerprint = _fingerprint("recursive")
    monkeypatch.setattr(
        config,
        "GOLD_MAPPING_PATH",
        output_dir / "recursive_gold_mapping.json",
    )
    eval_set = load_eval_set(store=store)
    assert len(eval_set["items"]) == csv_query_count

    recursive = run_retrieval_evaluation(
        store,
        eval_set,
        top_k=10,
        retrieval_mode="all",
        rewrite=False,
        route=False,
        parent_context=False,
    )
    recursive["chunking"] = "recursive"
    recursive["chunk_count"] = store.count()
    recursive["query_count"] = len(eval_set["items"])
    _write_json(output_dir / "recursive.json", recursive)

    comparison = {
        "semantic": {
            "run_id": semantic["run_id"],
            "metrics_by_mode": semantic["metrics_by_mode"],
        },
        "recursive": {
            "chunk_count": store.count(),
            "metrics_by_mode": recursive["metrics_by_mode"],
        },
        "deltas_recursive_minus_semantic": {
            mode: {
                metric: round(
                    recursive["metrics_by_mode"][mode][metric]
                    - semantic["metrics_by_mode"][mode][metric],
                    6,
                )
                for metric in (
                    "recall_at_k",
                    "precision_at_k",
                    "mrr",
                    "ndcg_at_k",
                    "latency_ms",
                )
            }
            for mode in semantic["metrics_by_mode"]
        },
        "query_count": csv_query_count,
        "rewrite": False,
        "top_k": 10,
    }
    _write_json(output_dir / "comparison.json", comparison)

    assert recursive["config"]["rewrite"] is False
    assert recursive["query_count"] == csv_query_count
    print(json.dumps(comparison, indent=2))
