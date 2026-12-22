import json
from pathlib import Path

import pytest

from company_supportbot.retrieval.catalog import (
    CatalogEntry,
    CorpusCatalog,
    load_catalog,
    save_catalog,
)


def test_catalog_round_trip_and_alias_matching(tmp_path: Path):
    catalog = CorpusCatalog(
        [
            CatalogEntry(
                document_id="doc-1",
                file_name="Agriculture Loan.pdf",
                summary="Agriculture loan eligibility and documents.",
                headers=["Key Features", "Who Can Apply?"],
                aliases=["agriculture loan", "farm loan"],
            )
        ]
    )
    path = tmp_path / "catalog.json"
    save_catalog(path, catalog)

    loaded = load_catalog(path)

    assert loaded.file_names() == ["Agriculture Loan.pdf"]
    assert loaded.by_file_names(["farm loan"])[0].document_id == "doc-1"


def test_catalog_rejects_duplicate_document_ids():
    with pytest.raises(ValueError, match="duplicate"):
        CorpusCatalog(
            [
                CatalogEntry("same", "one.pdf", "one", [], []),
                CatalogEntry("same", "two.pdf", "two", [], []),
            ]
        )


def test_catalog_json_is_structured(tmp_path: Path):
    path = tmp_path / "catalog.json"
    save_catalog(path, CorpusCatalog([]))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["documents"] == []
