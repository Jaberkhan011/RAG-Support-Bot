"""Read-only corpus document routes and per-document reindexing."""

import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from company_supportbot.documents import (
    document_pdf_path,
    get_document,
    list_documents,
)
from company_supportbot.ingestion.indexing import load_corpus
from company_supportbot.api.auth import require_admin_access, require_api_access

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/documents",
    tags=["documents"],
    dependencies=[Depends(require_api_access)],
)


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


@router.post("/{document_id}/reindex", dependencies=[Depends(require_admin_access)])
def reindex_document(document_id: str):
    _document_or_404(document_id)
    try:
        store = load_corpus(rebuild_ids={document_id})
    except Exception:
        logger.exception("Failed to reindex document %s", document_id)
        raise HTTPException(
            status_code=500,
            detail="The document could not be reindexed.",
        )
    document = get_document(document_id)
    return {
        "success": True,
        "document_id": document_id,
        "chunks": document["chunks"],
        "corpus_chunks": store.count(),
    }
