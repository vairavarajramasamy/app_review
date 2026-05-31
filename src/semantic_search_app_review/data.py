from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import random
from datasets import Dataset, load_dataset


@dataclass(frozen=True)
class ReviewDoc:
    doc_id: str
    text: str
    app_name: str
    rating: int


@dataclass(frozen=True)
class QueryItem:
    query_id: str
    text: str
    relevant_doc_ids: set[str]


TEXT_CANDIDATES = [
    "review",
    "review_text",
    "content",
    "text",
    "body",
    "translated_review",
]
APP_CANDIDATES = ["app_name", "app", "package_name", "package", "app_id", "appId"]
RATING_CANDIDATES = ["rating", "score", "star", "stars", "label"]


class DatasetSchemaError(RuntimeError):
    pass


def _find_column(columns: Iterable[str], candidates: list[str]) -> str:
    lowered = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    raise DatasetSchemaError(
        f"Could not find any of columns {candidates} in dataset columns: {list(columns)}"
    )


def _safe_int(value: object) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return -1


def load_app_reviews(dataset_name: str, split: str, max_docs: int) -> list[ReviewDoc]:
    candidate_names = [dataset_name]
    if dataset_name == "app_review":
        candidate_names.append("app_reviews")

    dataset_obj: Dataset | None = None
    last_error: Exception | None = None
    for name in candidate_names:
        try:
            dataset_obj = load_dataset(name, split=split)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if dataset_obj is None:
        raise RuntimeError(
            f"Could not load dataset from candidates {candidate_names}. Last error: {last_error}"
        )

    columns = list(dataset_obj.features.keys())
    text_col = _find_column(columns, TEXT_CANDIDATES)
    app_col = _find_column(columns, APP_CANDIDATES)
    rating_col = _find_column(columns, RATING_CANDIDATES)

    docs: list[ReviewDoc] = []
    for idx, row in enumerate(dataset_obj):
        text = str(row.get(text_col, "")).strip()
        app_name = str(row.get(app_col, "unknown_app")).strip() or "unknown_app"
        rating = _safe_int(row.get(rating_col))

        if not text or rating < 0:
            continue

        docs.append(
            ReviewDoc(
                doc_id=f"doc_{idx}",
                text=text,
                app_name=app_name,
                rating=rating,
            )
        )
        if len(docs) >= max_docs:
            break

    if not docs:
        raise RuntimeError("No valid documents were extracted from the dataset.")

    return docs


def build_queries(
    docs: list[ReviewDoc],
    num_queries: int,
    seed: int,
) -> list[QueryItem]:
    grouped: dict[tuple[str, int], list[ReviewDoc]] = {}
    for doc in docs:
        key = (doc.app_name, doc.rating)
        grouped.setdefault(key, []).append(doc)

    # Keep groups where we have at least two items so relevance can include "other" docs.
    eligible_groups = {k: v for k, v in grouped.items() if len(v) >= 2}
    if not eligible_groups:
        raise RuntimeError(
            "Not enough grouped data to build query relevance labels. Need at least two reviews per (app, rating)."
        )

    rng = random.Random(seed)
    groups = list(eligible_groups.items())
    rng.shuffle(groups)

    queries: list[QueryItem] = []
    for app_rating, group_docs in groups:
        if len(queries) >= num_queries:
            break

        app_name, rating = app_rating
        anchor = rng.choice(group_docs)
        relevance = {doc.doc_id for doc in group_docs if doc.doc_id != anchor.doc_id}
        if not relevance:
            continue

        query_text = f"User reviews about {app_name} with rating {rating} stars"
        queries.append(
            QueryItem(
                query_id=f"q_{len(queries)}",
                text=query_text,
                relevant_doc_ids=relevance,
            )
        )

    if not queries:
        raise RuntimeError("Failed to build any evaluation queries.")

    return queries
