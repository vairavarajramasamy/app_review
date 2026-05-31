from __future__ import annotations

from dataclasses import dataclass
from math import log2


@dataclass(frozen=True)
class Metrics:
    recall_at_k: float
    precision_at_k: float
    mrr_at_k: float
    ndcg_at_k: float


def _dcg(binary_rels: list[int]) -> float:
    return sum(rel / log2(rank + 2) for rank, rel in enumerate(binary_rels))


def evaluate_run(
    ranked_doc_ids: dict[str, list[str]],
    relevance_map: dict[str, set[str]],
    top_k: int,
) -> Metrics:
    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []

    for query_id, preds in ranked_doc_ids.items():
        gold = relevance_map.get(query_id, set())
        if not gold:
            continue

        top_preds = preds[:top_k]
        hits = [1 if doc_id in gold else 0 for doc_id in top_preds]
        hit_count = sum(hits)

        recalls.append(hit_count / max(len(gold), 1))
        precisions.append(hit_count / max(top_k, 1))

        rr = 0.0
        for idx, hit in enumerate(hits, start=1):
            if hit:
                rr = 1.0 / idx
                break
        mrrs.append(rr)

        ideal_hits = [1] * min(len(gold), top_k)
        ndcg = _dcg(hits) / _dcg(ideal_hits) if ideal_hits else 0.0
        ndcgs.append(ndcg)

    if not recalls:
        return Metrics(0.0, 0.0, 0.0, 0.0)

    return Metrics(
        recall_at_k=sum(recalls) / len(recalls),
        precision_at_k=sum(precisions) / len(precisions),
        mrr_at_k=sum(mrrs) / len(mrrs),
        ndcg_at_k=sum(ndcgs) / len(ndcgs),
    )
