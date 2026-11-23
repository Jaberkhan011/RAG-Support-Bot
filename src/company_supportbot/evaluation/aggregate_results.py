"""CSV export of grouped retrieval metrics."""

import csv
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import company_supportbot.config as config


CSV_FIELDS = [
    "Category",
    "Name",
    "Count",
    "Avg Recall@k",
    "Avg Recall@k/2",
    "Avg Precision@k",
    "Avg Precision@k/2",
    "Avg MRR",
    "Avg NDCG@k",
    "Avg NDCG@k/2",
]
METRIC_FIELDS = [
    ("Avg Recall@k", "recall_at_k"),
    ("Avg Recall@k/2", "recall_at_k_half"),
    ("Avg Precision@k", "precision_at_k"),
    ("Avg Precision@k/2", "precision_at_k_half"),
    ("Avg MRR", "mrr"),
    ("Avg NDCG@k", "ndcg_at_k"),
    ("Avg NDCG@k/2", "ndcg_at_k_half"),
]


def _group_rows(items: list[dict], category: str, key: str) -> list[dict]:
    groups = defaultdict(list)
    for item in items:
        name = str(item.get(key) or "Unknown")
        groups[name].append(item.get("metrics", {}))

    rows = []
    for name in sorted(groups, key=str.casefold):
        metrics = groups[name]
        row = {"Category": category, "Name": name, "Count": str(len(metrics))}
        for label, field in METRIC_FIELDS:
            average = sum(float(metric.get(field, 0.0)) for metric in metrics) / len(metrics)
            row[label] = f"{average:.4f}"
        rows.append(row)
    return rows


def write_results_aggregate(result: dict, path: Path | None = None) -> Path:
    path = Path(path or config.RESULTS_AGGREGATE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = result.get("items", [])
    rows = _group_rows(items, "query_type", "query_type")
    rows.extend(_group_rows(items, "enterprise", "enterprise_name"))

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as temporary:
        writer = csv.DictWriter(temporary, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)
    return path
