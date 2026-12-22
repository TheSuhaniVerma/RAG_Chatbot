"""Lightweight CPU-only visualization helpers (NumPy + pandas + scikit-learn PCA)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from langchain_community.vectorstores import FAISS
from sklearn.decomposition import PCA

from module.document_processor import extract_docs_and_vectors
from module.retriever import RetrievedChunk


def build_chunk_stats_df(vectorstore: FAISS) -> pd.DataFrame:
    """Return per-chunk metadata and sizing stats for inspector charts and tables."""
    docs, _ = extract_docs_and_vectors(vectorstore)
    rows: list[dict[str, object]] = []
    for idx, doc in enumerate(docs):
        text = doc.page_content or ""
        rows.append(
            {
                "faiss_index": idx,
                "chunk_id": doc.metadata.get("chunk_id", f"chunk_{idx}"),
                "source": doc.metadata.get("source", "unknown"),
                "page": int(doc.metadata.get("page", 1)),
                "char_count": len(text),
                "word_count": len(text.split()),
                "preview": (text[:140] + "...") if len(text) > 140 else text,
            }
        )
    return pd.DataFrame(rows)


def build_retrieval_scores_df(chunks: list[RetrievedChunk]) -> pd.DataFrame:
    """Convert RetrievedChunk objects into a tidy DataFrame for score charts."""
    rows: list[dict[str, object]] = []
    for chunk in chunks:
        source = chunk.doc.metadata.get("source", "unknown")
        page = int(chunk.doc.metadata.get("page", 1))
        chunk_id = chunk.doc.metadata.get("chunk_id", f"chunk_{chunk.faiss_index}")
        rows.append(
            {
                "rank": chunk.rank,
                "label": f"#{chunk.rank} {source} (p.{page})",
                "chunk_id": chunk_id,
                "source": source,
                "page": page,
                "dense_cosine": round(chunk.dense_score, 4),
                "bm25": round(chunk.bm25_score, 4) if chunk.bm25_score is not None else 0.0,
                "combined_score": round(chunk.combined_score, 4),
            }
        )
    return pd.DataFrame(rows)


def compute_pca_projection(
    vectorstore: FAISS,
    query_vector: np.ndarray | None = None,
    retrieved_indices: set[int] | None = None,
    query_text: str | None = None,
) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Project stored FAISS vectors (+ optional query vector) into 2D PCA coordinates.

    Returns:
        (dataframe, (pc1_variance_pct, pc2_variance_pct))
    """
    docs, matrix = extract_docs_and_vectors(vectorstore)
    if not docs or matrix.size == 0:
        return pd.DataFrame(), (0.0, 0.0)

    retrieved = retrieved_indices or set()
    has_query = query_vector is not None and query_vector.size == matrix.shape[1]

    combined = np.vstack([matrix, query_vector.reshape(1, -1)]) if has_query else matrix

    if combined.shape[0] < 2 or combined.shape[1] < 2:
        coords = np.zeros((combined.shape[0], 2), dtype=np.float32)
        var_pct = (0.0, 0.0)
    else:
        n_components = min(2, combined.shape[0], combined.shape[1])
        pca = PCA(n_components=n_components, random_state=42)
        projected = pca.fit_transform(combined)
        if n_components == 1:
            coords = np.hstack([projected, np.zeros((projected.shape[0], 1), dtype=np.float32)])
            var_pct = (float(pca.explained_variance_ratio_[0] * 100), 0.0)
        else:
            coords = projected
            var_pct = (
                float(pca.explained_variance_ratio_[0] * 100),
                float(pca.explained_variance_ratio_[1] * 100),
            )

    rows: list[dict[str, object]] = []
    for idx, doc in enumerate(docs):
        text = doc.page_content or ""
        role = "Retrieved" if idx in retrieved else "Document Chunk"
        rows.append(
            {
                "x": float(coords[idx, 0]),
                "y": float(coords[idx, 1]),
                "role": role,
                "source": doc.metadata.get("source", "unknown"),
                "page": int(doc.metadata.get("page", 1)),
                "chunk_id": doc.metadata.get("chunk_id", f"chunk_{idx}"),
                "label": f"{doc.metadata.get('source', 'unknown')} p.{int(doc.metadata.get('page', 1))}",
                "preview": (text[:120] + "...") if len(text) > 120 else text,
                "size": 160 if idx in retrieved else 65,
            }
        )

    if has_query:
        q_idx = len(docs)
        q_preview = (query_text or "Latest query")[:120]
        rows.append(
            {
                "x": float(coords[q_idx, 0]),
                "y": float(coords[q_idx, 1]),
                "role": "Query",
                "source": "Query",
                "page": 0,
                "chunk_id": "query",
                "label": "Your Query",
                "preview": q_preview,
                "size": 260,
            }
        )

    return pd.DataFrame(rows), var_pct
