"""Centralized configuration for DocuMind loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

from dotenv import load_dotenv

load_dotenv()

VALID_RETRIEVAL_MODES = ("dense", "hybrid")


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class RAGConfig:
    """Immutable configuration controlling reproducibility and retrieval."""

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.2")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    temperature: float = _get_float("TEMPERATURE", 0.0)
    seed: int = _get_int("SEED", 42)
    chunk_size: int = _get_int("CHUNK_SIZE", 800)
    chunk_overlap: int = _get_int("CHUNK_OVERLAP", 120)
    top_k: int = _get_int("TOP_K", 4)
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid").lower()
    rrf_k: int = _get_int("RRF_K", 60)
    vectorstore_dir: str = os.getenv("VECTORSTORE_DIR", "vectorstore_data")

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0.")
        if self.retrieval_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"retrieval_mode must be one of {VALID_RETRIEVAL_MODES}.")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1.")

    def index_signature(self) -> dict[str, object]:
        """Return parameters that require rebuilding the FAISS index if changed."""
        return {
            "embed_model": self.embed_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
