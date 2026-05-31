from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from openai import OpenAI
from sentence_transformers import CrossEncoder, SentenceTransformer

from .data import QueryItem, ReviewDoc


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class OSSBiEncoder:
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        return np.asarray(vectors, dtype=np.float32)


class OpenAIEmbeddingEncoder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.client = OpenAI()

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        batch_size = 128
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self.client.embeddings.create(model=self.model_name, input=batch)
            vectors.extend(item.embedding for item in response.data)

        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float


class VectorRetriever:
    def __init__(self, docs: list[ReviewDoc], encoder: Encoder) -> None:
        self.docs = docs
        self.encoder = encoder
        self.doc_ids = [doc.doc_id for doc in docs]
        self.doc_texts = [doc.text for doc in docs]
        self.doc_vectors = encoder.encode(self.doc_texts)

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        query_vec = self.encoder.encode([query])[0]
        scores = np.dot(self.doc_vectors, query_vec)
        top_indices = np.argsort(-scores)[:top_k]
        return [
            SearchHit(doc_id=self.doc_ids[idx], score=float(scores[idx])) for idx in top_indices
        ]


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[SearchHit],
        doc_text_by_id: dict[str, str],
        top_k: int,
    ) -> list[SearchHit]:
        pairs = [(query, doc_text_by_id[item.doc_id]) for item in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        rescored = [
            SearchHit(doc_id=item.doc_id, score=float(score))
            for item, score in zip(candidates, scores)
        ]
        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_k]


def run_retrieval(
    docs: list[ReviewDoc],
    queries: list[QueryItem],
    encoder: Encoder,
    top_k: int,
    candidate_k: int,
    cross_encoder_model: str | None = None,
) -> dict[str, list[str]]:
    retriever = VectorRetriever(docs=docs, encoder=encoder)
    doc_text_by_id = {doc.doc_id: doc.text for doc in docs}

    reranker = CrossEncoderReranker(cross_encoder_model) if cross_encoder_model else None

    ranked_ids: dict[str, list[str]] = {}
    for query in queries:
        initial_hits = retriever.search(query.text, top_k=candidate_k)
        if reranker:
            final_hits = reranker.rerank(
                query=query.text,
                candidates=initial_hits,
                doc_text_by_id=doc_text_by_id,
                top_k=top_k,
            )
        else:
            final_hits = initial_hits[:top_k]

        ranked_ids[query.query_id] = [hit.doc_id for hit in final_hits]

    return ranked_ids
