"""Expand ranked child hits into deduplicated, bounded parent context."""


def expand_child_hits(store, rows, scores, *, max_parents: int, max_chars: int) -> dict:
    grouped = {}
    for row, score in zip(rows, scores):
        metadata = store.metadatas[row] or {}
        parent_id = metadata.get("parent_id")
        if not parent_id:
            raise ValueError(f"child row {row} has no parent_id")
        if parent_id not in store.parents:
            raise ValueError(f"missing parent record for {parent_id}")
        grouped.setdefault(parent_id, {"score": score, "rows": []})["rows"].append(row)

    parent_ids = list(grouped)[:max(0, max_parents)]
    documents, metadatas, selected_rows = [], [], []
    used_chars = 0
    for parent_id in parent_ids:
        parent = store.parents[parent_id]
        text = str(parent.get("text", ""))
        remaining = max_chars - used_chars
        if remaining <= 0:
            break
        text = text[:remaining]
        if not text:
            continue
        matched_rows = grouped[parent_id]["rows"]
        matched_ids = [store.metadatas[row].get("child_id") for row in matched_rows]
        metadata = dict(parent)
        metadata["parent_id"] = parent_id
        metadata["matched_child_ids"] = [value for value in matched_ids if value is not None]
        documents.append(text)
        metadatas.append(metadata)
        selected_rows.append(matched_rows[0])
        used_chars += len(text)
    return {
        "selected_child_rows": selected_rows,
        "parent_ids": parent_ids[: len(documents)],
        "context_documents": documents,
        "context_metadatas": metadatas,
    }
