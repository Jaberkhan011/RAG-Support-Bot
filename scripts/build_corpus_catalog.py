"""Build the structured corpus catalog with the local Ollama model."""

import json

from company_supportbot import config
from company_supportbot.ingestion.indexing import corpus_document_id, extract_pages
from company_supportbot.retrieval.catalog import (
    CorpusCatalog,
    extract_headers,
    generate_catalog_entry,
    save_catalog,
)


def main() -> None:
    entries = []
    pdfs = sorted(config.CORPUS_DIR.rglob("*.pdf"), key=lambda path: path.name.casefold())
    for pdf_path in pdfs:
        pages = extract_pages(pdf_path)
        text = "\n\n".join(page["text"] for page in pages)
        try:
            document_id = corpus_document_id(pdf_path)
        except ValueError:
            document_id = "document_" + pdf_path.stem
        entry = generate_catalog_entry(
            document_id,
            pdf_path.name,
            text,
            extract_headers(text),
        )
        entries.append(entry)
        print(f"[CATALOG] {pdf_path.name}")
    save_catalog(config.CORPUS_CATALOG_PATH, CorpusCatalog(entries))
    print(json.dumps({"path": str(config.CORPUS_CATALOG_PATH), "documents": len(entries)}))


if __name__ == "__main__":
    main()
