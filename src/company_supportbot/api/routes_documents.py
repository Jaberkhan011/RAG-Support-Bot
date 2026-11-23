"""Read-only corpus document routes and per-document reindexing."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from company_supportbot.documents import (
    document_pdf_path,
    get_document,
    list_documents,
)
from company_supportbot.ingestion.indexing import load_corpus

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _document_or_404(document_id: str) -> dict:
    try:
        return get_document(document_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("")
def documents():
    return {"documents": list_documents()}


@router.get("/{document_id}/file")
def view_document(document_id: str):
    record = _document_or_404(document_id)
    path = document_pdf_path(record)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Corpus PDF is no longer available.")
    return FileResponse(path, media_type="application/pdf", filename=record["name"])


@router.post("/{document_id}/reindex")
def reindex_document(document_id: str):
    _document_or_404(document_id)
    try:
        store = load_corpus(rebuild_ids={document_id})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    document = get_document(document_id)
    return {
        "success": True,
        "document_id": document_id,
        "chunks": document["chunks"],
        "corpus_chunks": store.count(),
    }
