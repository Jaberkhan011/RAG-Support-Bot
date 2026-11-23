"""Load the supplied query CSV and map its supporting facts to corpus chunks."""

import csv
import difflib
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import company_supportbot.config as config
from company_supportbot.state import state

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).translate(
        str.maketrans(
            {
                "\u2018": "'",
                "\u2019": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u2010": "-",
                "\u2011": "-",
                "\u2012": "-",
                "\u2013": "-",
                "\u2014": "-",
                "\u2212": "-",
            }
        )
    )
    return _WHITESPACE_RE.sub(" ", value).strip().casefold()


def normalize_stem(filename: str) -> str:
    return "".join(_TOKEN_RE.findall(normalize_text(Path(filename).stem)))


def _chunk_match(fact: str, chunk: str, threshold: float) -> tuple[bool, str | None]:
    normalized_fact = normalize_text(fact)
    normalized_chunk = normalize_text(chunk)
    if normalized_fact and normalized_fact in normalized_chunk:
        return True, "contains"

    fact_words = _TOKEN_RE.findall(normalized_fact)
    fact_tokens = set(fact_words)
    chunk_tokens = set(_TOKEN_RE.findall(normalized_chunk))
    overlap = len(fact_tokens & chunk_tokens) / len(fact_tokens) if fact_tokens else 0
    if overlap >= threshold:
        return True, "token_overlap"

    if not normalized_fact or overlap < threshold * 0.5:
        return False, None
    sentences = re.split(r"(?<=[.!?;])\s+", normalized_chunk)
    candidates = [sentence for sentence in sentences if sentence]
    candidates.extend(
        f"{sentences[index]} {sentences[index + 1]}"
        for index in range(len(sentences) - 1)
        if sentences[index] and sentences[index + 1]
    )
    if any(
        difflib.SequenceMatcher(
            None, normalized_fact, candidate, autojunk=False
        ).ratio()
        >= threshold
        for candidate in candidates
    ):
        return True, "fuzzy"
    return False, None


def _source_candidates(store, filename: str) -> list[int]:
    stem = normalize_stem(filename)
    return [
        row
        for row, metadata in enumerate(store.metadatas)
        if normalize_stem(str(metadata.get("source", ""))) == stem
    ]


def _map_fact(store, fact: dict) -> dict:
    text = fact.get("text")
    filename = fact.get("filename")
    if not isinstance(text, str) or not text.strip():
        return {
            "filename": filename,
            "text": text or "",
            "rows": [],
            "chunk_ids": [],
            "match_methods": [],
            "matched": False,
        }

    source_rows = (
        _source_candidates(store, filename) if isinstance(filename, str) else []
    )
    candidates = source_rows or list(range(len(store.texts)))
    matches = [
        (row, method)
        for row in candidates
        if (
            matched := _chunk_match(
                text, store.texts[row], config.EVAL_GOLD_MATCH_THRESHOLD
            )
        )[0]
        for method in [matched[1]]
    ]
    if not matches and source_rows:
        matches = [
            (row, method)
            for row in range(len(store.texts))
            if (
                matched := _chunk_match(
                    text, store.texts[row], config.EVAL_GOLD_MATCH_THRESHOLD
                )
            )[0]
            for method in [matched[1]]
        ]
    rows = [row for row, _ in matches]
    return {
        "filename": filename,
        "text": text,
        "rows": rows,
        "chunk_ids": [store.metadatas[row].get("chunk_id", row) for row in rows],
        "match_methods": [method for _, method in matches],
        "matched": bool(rows),
    }


def load_eval_set(store=None) -> dict:
    store = store or state.store
    if store is None:
        raise RuntimeError("The fixed corpus is not loaded.")
    if not config.EVAL_QUERIES_CSV.is_file():
        raise FileNotFoundError(
            f"Evaluation query CSV does not exist: {config.EVAL_QUERIES_CSV}"
        )
    if not 0 < config.EVAL_GOLD_MATCH_THRESHOLD <= 1:
        raise ValueError(
            "EVAL_GOLD_MATCH_THRESHOLD must be greater than 0 and at most 1."
        )

    csv_digest = hashlib.sha256(config.EVAL_QUERIES_CSV.read_bytes()).hexdigest()
    cache = {}
    if config.GOLD_MAPPING_PATH.is_file():
        cache = json.loads(config.GOLD_MAPPING_PATH.read_text(encoding="utf-8"))
    cache_matches = (
        cache.get("csv_sha256") == csv_digest
        and cache.get("corpus_fingerprint") == state.corpus_fingerprint
        and cache.get("threshold") == config.EVAL_GOLD_MATCH_THRESHOLD
    )

    with config.EVAL_QUERIES_CSV.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"Enterprise Name", "Query Type", "Query", "Supporting Facts"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "Evaluation CSV must contain columns: " + ", ".join(sorted(required))
            )
        rows = list(reader)

    if cache_matches and len(cache.get("items", [])) == len(rows):
        mapped_items = cache["items"]
    else:
        mapped_items = []
        for row_number, row in enumerate(rows, start=2):
            try:
                facts = json.loads(row["Supporting Facts"])
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid Supporting Facts JSON on CSV line {row_number}."
                ) from exc
            if not isinstance(facts, list):
                raise ValueError(
                    f"Supporting Facts must be a JSON list on CSV line {row_number}."
                )
            fact_matches = [_map_fact(store, fact) for fact in facts]
            gold_rows = sorted(
                {chunk_row for match in fact_matches for chunk_row in match["rows"]}
            )
            mapped_items.append(
                {
                    "id": row_number - 1,
                    "enterprise_name": row["Enterprise Name"],
                    "query_type": row["Query Type"],
                    "question": row["Query"],
                    "supporting_facts": fact_matches,
                    "reference_contexts": [
                        match["text"] for match in fact_matches if match["text"]
                    ],
                    "rows": gold_rows,
                    "chunk_ids": sorted(
                        {
                            chunk_id
                            for match in fact_matches
                            for chunk_id in match["chunk_ids"]
                        }
                    ),
                    "unmatched_facts": [
                        {
                            "filename": match["filename"],
                            "text": match["text"],
                        }
                        for match in fact_matches
                        if not match["matched"]
                    ],
                }
            )
        cache = {
            "csv_sha256": csv_digest,
            "corpus_fingerprint": state.corpus_fingerprint,
            "threshold": config.EVAL_GOLD_MATCH_THRESHOLD,
            "items": mapped_items,
        }
        config.GOLD_MAPPING_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    all_unmatched = [
        {
            "query_id": item["id"],
            "query_type": item["query_type"],
            **fact,
        }
        for item in mapped_items
        for fact in item["unmatched_facts"]
    ]
    excluded_items = [item for item in mapped_items if item["unmatched_facts"]]
    # An item with even one unmatched Supporting Fact cannot be scored fairly:
    # its gold context is incomplete. Keep the mapping cache intact for audit,
    # but exclude those queries from both evaluation workflows.
    mapped_items = [item for item in mapped_items if not item["unmatched_facts"]]
    matched_fact_count = sum(
        1
        for item in mapped_items
        for fact in item["supporting_facts"]
        if fact["matched"]
    )
    return {
        "dataset_id": config.DATASET_ID,
        "created_at": None,
        "csv_path": str(config.EVAL_QUERIES_CSV),
        "corpus_fingerprint": state.corpus_fingerprint,
        "query_count": len(mapped_items),
        "excluded_query_count": len(excluded_items),
        "source_query_count": len(rows),
        "supporting_fact_count": sum(
            len(item["supporting_facts"]) for item in mapped_items
        ),
        "matched_fact_count": sum(
            1
            for item in mapped_items
            for fact in item["supporting_facts"]
            if fact["matched"]
        ),
        "unmatched_fact_count": len(all_unmatched),
        "unmatched_facts": all_unmatched,
        "items": mapped_items,
    }
