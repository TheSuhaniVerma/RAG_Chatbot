"""Dense (FAISS) and Hybrid (FAISS + BM25 via RRF) retrieval with transparent scores."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from module.config import RAGConfig
from module.document_processor import extract_docs_and_vectors
from module.utilities import Timer

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk along with scoring diagnostics for UI and eval."""

    doc: Document
    rank: int
    faiss_index: int
    dense_score: float
    bm25_score: float | None
    combined_score: float


def tokenize(text: str) -> list[str]:
    """Lightweight lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


def _cosine_similarities(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    if matrix.size == 0 or vector.size == 0:
        return np.array([], dtype=np.float32)
    doc_norms = np.linalg.norm(matrix, axis=1)
    q_norm = float(np.linalg.norm(vector))
    if q_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    safe_norms = np.where(doc_norms == 0.0, 1.0, doc_norms)
    return (matrix @ vector) / (safe_norms * q_norm)


def retrieve(
    query: str,
    vectorstore: FAISS,
    embeddings: Embeddings,
    config: RAGConfig,
    mode: str | None = None,
    top_k: int | None = None,
) -> tuple[list[RetrievedChunk], float, np.ndarray]:
    """Retrieve top-k chunks using either dense cosine similarity or hybrid RRF fusion.

    Returns:
        (retrieved_chunks, retrieval_ms, query_vector)
    """
    active_mode = (mode or config.retrieval_mode).lower()
    k = top_k if top_k is not None else config.top_k

    with Timer() as timer:
        docs, matrix = extract_docs_and_vectors(vectorstore)
        if not docs:
            return [], timer.elapsed_ms, np.array([], dtype=np.float32)

        q_vec = np.asarray(embeddings.embed_query(query), dtype=np.float32)
        dense_sims = _cosine_similarities(matrix, q_vec)
        k = min(k, len(docs))

        dense_order = np.argsort(-dense_sims)

        if active_mode == "dense":
            results = [
                RetrievedChunk(
                    doc=docs[int(idx)],
                    rank=rank,
                    faiss_index=int(idx),
                    dense_score=float(dense_sims[int(idx)]),
                    bm25_score=None,
                    combined_score=float(dense_sims[int(idx)]),
                )
                for rank, idx in enumerate(dense_order[:k], start=1)
            ]
        else:
            # Hybrid: fuse Dense FAISS rank + BM25 rank via Reciprocal Rank Fusion (RRF).
            corpus_tokens = [tokenize(d.page_content) for d in docs]
            bm25 = BM25Okapi(corpus_tokens)
            bm25_scores = np.asarray(bm25.get_scores(tokenize(query)), dtype=np.float64)
            bm25_order = np.argsort(-bm25_scores)

            candidate_depth = min(len(docs), max(k * 3, 12))
            rrf_scores: dict[int, float] = {}

            for rank, idx in enumerate(dense_order[:candidate_depth], start=1):
                i = int(idx)
                rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (config.rrf_k + rank)

            for rank, idx in enumerate(bm25_order[:candidate_depth], start=1):
                i = int(idx)
                # Only boost BM25 hits that actually share query terms.
                if bm25_scores[i] > 0.0:
                    rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (config.rrf_k + rank)

            fused_indices = sorted(
                rrf_scores.keys(),
                key=lambda i: (rrf_scores[i], float(dense_sims[i])),
                reverse=True,
            )[:k]

            results = [
                RetrievedChunk(
                    doc=docs[i],
                    rank=rank,
                    faiss_index=i,
                    dense_score=float(dense_sims[i]),
                    bm25_score=float(bm25_scores[i]),
                    combined_score=float(rrf_scores[i]),
                )
                for rank, i in enumerate(fused_indices, start=1)
            ]

    return results, timer.elapsed_ms, q_vec
