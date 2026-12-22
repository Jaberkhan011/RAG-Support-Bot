"""Structured document catalog used for corpus routing."""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable
from urllib.request import Request, urlopen

import company_supportbot.config as config


@dataclass(frozen=True)
class CatalogEntry:
    document_id: str
    file_name: str
    summary: str
    headers: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)


class CorpusCatalog:
    def __init__(self, entries: Iterable[CatalogEntry]):
        self.entries = list(entries)
        ids = [entry.document_id for entry in self.entries]
        names = [entry.file_name.casefold() for entry in self.entries]
        if len(ids) != len(set(ids)) or len(names) != len(set(names)):
            raise ValueError("catalog contains duplicate document IDs or filenames")

    def file_names(self) -> list[str]:
        return [entry.file_name for entry in self.entries]

    def by_file_names(self, names: list[str]) -> list[CatalogEntry]:
        wanted = {str(name).strip().casefold() for name in names if str(name).strip()}
        result = []
        for entry in self.entries:
            choices = {entry.file_name.casefold(), *(alias.casefold() for alias in entry.aliases)}
            if choices & wanted:
                result.append(entry)
        return result

    def as_prompt_text(self) -> str:
        return "\n".join(
            f"- {entry.file_name}: {entry.summary}; headers: {', '.join(entry.headers)}"
            for entry in self.entries
        )


def save_catalog(path: Path, catalog: CorpusCatalog) -> None:
    Path(path).write_text(
        json.dumps(
            {"version": 1, "documents": [asdict(entry) for entry in catalog.entries]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_catalog(path: Path) -> CorpusCatalog:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != 1 or not isinstance(data.get("documents"), list):
        raise ValueError("unsupported corpus catalog format")
    return CorpusCatalog(CatalogEntry(**entry) for entry in data["documents"])


def _fallback_entry(document_id: str, file_name: str, text: str, headers: list[str]) -> CatalogEntry:
    summary = f"Reference information contained in {file_name}."
    return CatalogEntry(document_id, file_name, summary, headers[:20], [])


def generate_catalog_entry(
    document_id: str, file_name: str, text: str, headers: list[str]
) -> CatalogEntry:
    """Summarize one PDF with Ollama, falling back deterministically if unavailable."""
    fallback = _fallback_entry(document_id, file_name, text, headers)
    prompt = (
        "Return JSON only with keys summary, headers, aliases. Summarize this document "
        "for a retrieval router in at most 35 words. Preserve useful section headers and "
        "provide up to five lowercase aliases.\n\n"
        f"Filename: {file_name}\nCandidate headers: {headers[:20]}\nText:\n{text[:12000]}"
    )
    try:
        request = Request(
            f"{config.OLLAMA_HOST}/api/generate",
            data=json.dumps(
                {"model": config.ROUTER_MODEL, "prompt": prompt, "stream": False, "format": "json"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=config.ROUTER_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
        result = json.loads(payload.get("response", "{}"))
        summary = str(result.get("summary", "")).strip() or fallback.summary
        result_headers = [str(value).strip() for value in result.get("headers", []) if str(value).strip()]
        aliases = [str(value).strip() for value in result.get("aliases", []) if str(value).strip()]
        return CatalogEntry(document_id, file_name, summary, result_headers or headers[:20], aliases[:5])
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return fallback


def extract_headers(text: str) -> list[str]:
    """Extract Markdown-like and short title-case lines for the router input."""
    headers = []
    for raw_line in text.splitlines():
        line = re.sub(r"^\s*#+\s*", "", raw_line).strip()
        if not line or len(line) > 120 or line.endswith((".", ":")):
            continue
        words = line.split()
        if raw_line.lstrip().startswith("#") or (len(words) <= 10 and line[:1].isupper()):
            if line not in headers:
                headers.append(line)
    return headers[:20]
