"""
RAG (Retrieval-Augmented Generation) engine for the SSA FAQ corpus.

Workflow:
  1. Embed every FAQ entry (question + answer) with OpenAI text-embedding-3-small.
  2. On a user query:
       a. Embed the query.
       b. Compute cosine similarity against all stored embeddings.
       c. If the best match is below SIMILARITY_THRESHOLD → return "No Content".
       d. Otherwise pass the top-K entries to GPT as context and return a
          synthesised answer together with source URLs and match percentages.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

# ---------------------------------------------------------------------------
# Tuneable parameters
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
SIMILARITY_THRESHOLD = 0.30   # minimum cosine similarity to consider a match
TOP_K = 3                      # number of candidate passages to pass to GPT
EMBEDDINGS_CACHE = Path("ssa_faq_embeddings.npy")


class SSAFaqRAG:
    """
    RAG engine backed by OpenAI embeddings and a GPT chat model.

    Parameters
    ----------
    corpus : list[dict]
        Each item must have keys: ``question``, ``answer``, ``url``.
    """

    def __init__(self, corpus: list[dict]) -> None:
        self.corpus = corpus
        self.client = OpenAI()
        self._embeddings: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _embed(self, text: str) -> np.ndarray:
        """Return the embedding vector for *text* as a 1-D numpy array."""
        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text,
        )
        return np.array(response.data[0].embedding, dtype=np.float32)

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two 1-D vectors."""
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0.0:
            return 0.0
        return float(np.dot(a, b) / denom)

    # ------------------------------------------------------------------
    # Corpus indexing
    # ------------------------------------------------------------------

    def build_embeddings(self) -> None:
        """
        Create and persist embeddings for every FAQ entry.
        Loads from the on-disk cache when available.
        """
        if EMBEDDINGS_CACHE.exists():
            print(f"Loading embeddings from cache '{EMBEDDINGS_CACHE}' ...")
            self._embeddings = np.load(EMBEDDINGS_CACHE)
            print(f"  Loaded {len(self._embeddings)} embedding vectors.")
            return

        total = len(self.corpus)
        print(f"Creating embeddings for {total} FAQ entries ...")
        vectors: list[np.ndarray] = []

        for i, item in enumerate(self.corpus, 1):
            # Concatenate question + answer so both contribute to the embedding
            text = f"{item['question']}\n\n{item['answer']}"
            vectors.append(self._embed(text))
            if i % 20 == 0:
                print(f"  Embedded {i}/{total} ...")

        self._embeddings = np.stack(vectors)
        np.save(EMBEDDINGS_CACHE, self._embeddings)
        print(f"Embeddings saved to '{EMBEDDINGS_CACHE}'.")

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, user_query: str, top_k: int = TOP_K) -> dict[str, Any]:
        """
        Query the corpus and return a structured result.

        Returns
        -------
        dict
            On success::

                {
                    "status": "found",
                    "answer": str,          # GPT-synthesised answer
                    "sources": [
                        {
                            "rank": int,
                            "question": str,
                            "url": str,
                            "match_percentage": float,
                        },
                        ...
                    ]
                }

            When nothing meets the similarity threshold::

                {"status": "no_content", "message": "No Content"}
        """
        if self._embeddings is None:
            self.build_embeddings()

        # 1. Embed the user query
        query_vec = self._embed(user_query)

        # 2. Score all corpus entries
        similarities: list[float] = [
            self._cosine_similarity(query_vec, self._embeddings[i])
            for i in range(len(self.corpus))
        ]

        # 3. Rank descending
        ranked_indices = sorted(
            range(len(similarities)), key=lambda i: similarities[i], reverse=True
        )
        top_indices = ranked_indices[:top_k]
        best_score = similarities[top_indices[0]]

        # 4. Check threshold
        if best_score < SIMILARITY_THRESHOLD:
            return {"status": "no_content", "message": "No Content"}

        # 5. Collect matching entries (above threshold only)
        candidates = [
            {
                "rank": rank + 1,
                "question": self.corpus[idx]["question"],
                "answer": self.corpus[idx]["answer"],
                "url": self.corpus[idx]["url"],
                "match_percentage": round(similarities[idx] * 100, 2),
            }
            for rank, idx in enumerate(top_indices)
            if similarities[idx] >= SIMILARITY_THRESHOLD
        ]

        if not candidates:
            return {"status": "no_content", "message": "No Content"}

        # 6. Build GPT context from the candidates
        context_blocks = "\n\n---\n\n".join(
            f"Source [{c['rank']}] ({c['url']})\n"
            f"Q: {c['question']}\n"
            f"A: {c['answer']}"
            for c in candidates
        )

        system_prompt = (
            "You are a helpful assistant specialising in U.S. Social Security "
            "Administration (SSA) benefits. Answer the user's question using ONLY "
            "the provided FAQ excerpts. Be concise and factual. If the excerpts do "
            "not fully address the question, say so and suggest the user visit the "
            "source URL. Do not invent information."
        )

        user_message = (
            f"User question: {user_query}\n\n"
            f"Relevant FAQ excerpts:\n\n{context_blocks}"
        )

        chat_response = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
        )

        generated_answer = chat_response.choices[0].message.content.strip()

        # Strip answer fields before returning sources (keep display clean)
        sources = [
            {
                "rank": c["rank"],
                "question": c["question"],
                "url": c["url"],
                "match_percentage": c["match_percentage"],
            }
            for c in candidates
        ]

        return {
            "status": "found",
            "answer": generated_answer,
            "sources": sources,
        }
