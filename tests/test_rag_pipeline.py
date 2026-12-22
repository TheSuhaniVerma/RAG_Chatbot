"""Offline deterministic unit tests for DocuMind's core RAG modules."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from module.config import RAGConfig
from module.document_processor import (
    MANIFEST_FILE,
    RawDocumentFile,
    build_index_from_files,
    build_or_update_index,
    index_exists,
    load_manifest,
    remove_document_from_index,
)
from module.generator import build_prompt, contextualize_query, generate_answer, stream_answer
from module.retriever import retrieve
from module.utilities import sanitize_filename
from module.visualizer import (
    build_chunk_stats_df,
    build_retrieval_scores_df,
    compute_pca_projection,
)


class DeterministicFakeEmbeddings(Embeddings):
    """Bag-of-character-trigram hashed vectors (fast, offline, zero ML deps)."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        cleaned = text.lower()
        tokens = cleaned.split()
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % self.dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    def __init__(self, reply: str = "Grounded answer [alpha.md, p.1].") -> None:
        self.reply = reply
        self.last_prompt = ""

    def invoke(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.reply

    def stream(self, prompt: str):
        self.last_prompt = prompt
        for word in self.reply.split(" "):
            yield word + " "


def test_config_validation() -> None:
    cfg = RAGConfig(chunk_size=500, chunk_overlap=50, top_k=3, retrieval_mode="hybrid")
    assert cfg.index_signature()["chunk_size"] == 500

    with pytest.raises(ValueError):
        RAGConfig(chunk_size=200, chunk_overlap=200)

    with pytest.raises(ValueError):
        RAGConfig(retrieval_mode="invalid")

    with pytest.raises(ValueError):
        RAGConfig(top_k=0)


def test_sanitize_filename_prevents_traversal() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("my report (final).pdf") == "my_report_final_.pdf"
    assert sanitize_filename("...") == "document.txt"


def test_build_incremental_and_remove_index(tmp_path: Path) -> None:
    embeddings = DeterministicFakeEmbeddings()
    cfg = RAGConfig(chunk_size=200, chunk_overlap=30, vectorstore_dir=str(tmp_path / "vs"))

    doc_a = RawDocumentFile(
        name="alpha.md",
        data=b"DocuMind uses Ollama nomic-embed-text and FAISS for local semantic search. Error DM-309 means empty PDF.",
    )
    doc_b = RawDocumentFile(
        name="beta.txt",
        data=b"BM25 provides lexical matching for exact acronyms, error codes, and model names.",
    )

    # Initial build persists index.faiss, index.pkl, and manifest.json
    res1 = build_index_from_files([doc_a], cfg, embeddings=embeddings, persist=True)
    assert res1.vectorstore is not None
    assert res1.added_files == ["alpha.md"]
    assert index_exists(cfg.vectorstore_dir)
    assert (Path(cfg.vectorstore_dir) / MANIFEST_FILE).exists()

    # Re-uploading identical bytes skips re-embedding
    res2 = build_or_update_index([doc_a], cfg, embeddings=embeddings, persist=True)
    assert res2.added_files == []
    assert res2.skipped_files == ["alpha.md"]
    assert res2.rebuilt is False

    # Adding a new file merges incrementally
    res3 = build_or_update_index([doc_a, doc_b], cfg, embeddings=embeddings, persist=True)
    assert res3.added_files == ["beta.txt"]
    assert res3.skipped_files == ["alpha.md"]
    assert res3.vectorstore is not None
    manifest = load_manifest(cfg.vectorstore_dir)
    assert manifest is not None
    assert set(manifest["files"].keys()) == {"alpha.md", "beta.txt"}

    # Changing chunk_size triggers clean rebuild instead of mixing vectors
    cfg_new = RAGConfig(chunk_size=120, chunk_overlap=20, vectorstore_dir=str(tmp_path / "vs"))
    res4 = build_or_update_index([doc_a, doc_b], cfg_new, embeddings=embeddings, persist=True)
    assert res4.rebuilt is True

    # Removing one document keeps the remaining one intact
    updated_vs, updated_manifest = remove_document_from_index(
        "alpha.md", res4.vectorstore, res4.manifest, cfg_new, embeddings=embeddings, persist=True
    )
    assert updated_vs is not None
    assert updated_manifest is not None
    assert list(updated_manifest["files"].keys()) == ["beta.txt"]

    # Removing the final document clears the index cleanly
    empty_vs, empty_manifest = remove_document_from_index(
        "beta.txt", updated_vs, updated_manifest, cfg_new, embeddings=embeddings, persist=True
    )
    assert empty_vs is None
    assert empty_manifest is None
    assert not index_exists(cfg_new.vectorstore_dir)


def test_empty_or_unsupported_files_do_not_crash() -> None:
    embeddings = DeterministicFakeEmbeddings()
    cfg = RAGConfig(chunk_size=200, chunk_overlap=20)

    bad_files = [
        RawDocumentFile(name="empty.txt", data=b"   \n\n  "),
        RawDocumentFile(name="image.png", data=b"\x89PNG"),
    ]
    res = build_index_from_files(bad_files, cfg, embeddings=embeddings, persist=False)
    assert res.vectorstore is None
    assert len(res.warnings) == 2


def test_dense_and_hybrid_retrieval_and_generation() -> None:
    embeddings = DeterministicFakeEmbeddings()
    cfg = RAGConfig(chunk_size=300, chunk_overlap=40, top_k=2)

    docs = [
        RawDocumentFile(name="arch.md", data=b"Error DM-309 indicates an empty PDF with no extractable text."),
        RawDocumentFile(name="guide.md", data=b"RAG combines retrieval with generation to reduce hallucinations."),
        RawDocumentFile(name="docker.md", data=b"Docker Compose sets OLLAMA_BASE_URL to reach the host service."),
    ]
    res = build_index_from_files(docs, cfg, embeddings=embeddings, persist=False)
    assert res.vectorstore is not None

    dense_chunks, dense_ms, q_vec = retrieve("DM-309 error", res.vectorstore, embeddings, cfg, mode="dense")
    assert len(dense_chunks) == 2
    assert dense_ms >= 0.0
    assert q_vec.shape == (32,)
    assert dense_chunks[0].bm25_score is None

    hybrid_chunks, hybrid_ms, _ = retrieve("DM-309 error", res.vectorstore, embeddings, cfg, mode="hybrid")
    assert len(hybrid_chunks) == 2
    assert hybrid_ms >= 0.0
    assert hybrid_chunks[0].doc.metadata["source"] == "arch.md"
    assert hybrid_chunks[0].bm25_score is not None and hybrid_chunks[0].bm25_score > 0

    # Prompt preserves formatting and includes citations
    prompt = build_prompt("What is DM-309?", hybrid_chunks)
    assert "[arch.md, p.1]" in prompt

    llm = FakeLLM("DM-309 means empty PDF [arch.md, p.1].")
    answer, gen_ms = generate_answer("What is DM-309?", hybrid_chunks, cfg, llm=llm)
    assert "DM-309" in answer
    assert gen_ms >= 0.0

    streamed = "".join(stream_answer("What is DM-309?", hybrid_chunks, cfg, llm=llm)).strip()
    assert "DM-309" in streamed


def test_contextualize_query_expands_short_followups() -> None:
    history = [{"user": "What is FAISS?", "bot": "A vector library."}]
    assert "What is FAISS?" in contextualize_query("How does it work?", history)
    assert contextualize_query("Explain BM25 scoring in detail", history) == "Explain BM25 scoring in detail"


def test_visualizer_helpers() -> None:
    embeddings = DeterministicFakeEmbeddings()
    cfg = RAGConfig(chunk_size=300, chunk_overlap=40, top_k=2)

    docs = [
        RawDocumentFile(name="a.md", data=b"Neural networks learn layered representations of data."),
        RawDocumentFile(name="b.md", data=b"FAISS indexes dense vectors for similarity search."),
        RawDocumentFile(name="c.md", data=b"BM25 scores documents using keyword frequency and IDF."),
    ]
    res = build_index_from_files(docs, cfg, embeddings=embeddings, persist=False)
    assert res.vectorstore is not None

    chunks, _, q_vec = retrieve("similarity search vectors", res.vectorstore, embeddings, cfg, mode="hybrid")
    stats_df = build_chunk_stats_df(res.vectorstore)
    assert len(stats_df) == 3

    scores_df = build_retrieval_scores_df(chunks)
    assert list(scores_df["rank"]) == [1, 2]

    pca_df, var_pct = compute_pca_projection(
        res.vectorstore,
        query_vector=q_vec,
        retrieved_indices={c.faiss_index for c in chunks},
        query_text="similarity search vectors",
    )
    assert len(pca_df) == 4  # 3 chunks + 1 query
    assert "Query" in set(pca_df["role"])
    assert "Retrieved" in set(pca_df["role"])
    assert var_pct[0] >= 0.0
