"""Read-only views of the fixed PDF corpus."""

from pathlib import Path

from company_supportbot.config import CORPUS_DIR
from company_supportbot.state import state


def list_documents() -> list[dict]:
    return [document.copy() for document in state.corpus_documents]


def get_document(document_id: str) -> dict:
    for document in state.corpus_documents:
        if document["id"] == document_id:
            return document.copy()
    raise FileNotFoundError("Corpus document was not found.")


def document_pdf_path(record: dict) -> Path:
    path = Path(record["file_path"]).resolve()
    try:
        path.relative_to(CORPUS_DIR.resolve())
    except ValueError as exc:
        raise FileNotFoundError("Corpus PDF was not found.") from exc
    return path
