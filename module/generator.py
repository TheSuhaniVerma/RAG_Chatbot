"""Grounded answer generation using modern langchain-ollama with streaming and citations."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from langchain_ollama import OllamaLLM

from module.config import RAGConfig
from module.retriever import RetrievedChunk
from module.utilities import Timer

SYSTEM_PROMPT = """You are DocuMind, a precise local document assistant.
Answer the user's question using ONLY the provided context excerpts.

Rules:
1. Base every claim strictly on the context below; do not invent facts.
2. Cite supporting sources inline using the exact bracket format shown, e.g. [filename, p.1].
3. Preserve structure (bullet lists, numbers, code, or tables) when helpful.
4. If the answer is not supported by the context, respond exactly with:
   "I couldn't find that information in the uploaded documents."
"""

_FOLLOWUP_RE = re.compile(
    r"(^\s*(what about|how about|and\b|also\b|why\b|more\b)|\b(it|its|they|them|their|that|those|this|these)\b)",
    re.IGNORECASE,
)


def build_llm(config: RAGConfig) -> Any:
    """Instantiate a configured OllamaLLM runnable with temperature and seed bound."""
    base_llm = OllamaLLM(
        model=config.llm_model,
        base_url=config.ollama_base_url,
        temperature=config.temperature,
    )
    return base_llm.bind(options={"temperature": config.temperature, "seed": config.seed})


def contextualize_query(user_query: str, chat_history: list[dict[str, Any]] | None) -> str:
    """Zero-LLM-call follow-up expansion for short pronoun-led follow-up questions."""
    if not chat_history:
        return user_query
    if len(user_query.split()) <= 10 and _FOLLOWUP_RE.search(user_query):
        prev_user = chat_history[-1].get("user", "").strip()
        if prev_user:
            return f"{prev_user} — {user_query}"
    return user_query


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks while preserving markdown, lists, and line breaks."""
    blocks: list[str] = []
    for chunk in chunks:
        source = chunk.doc.metadata.get("source", "unknown")
        page = chunk.doc.metadata.get("page", 1)
        blocks.append(f"[{source}, p.{page}]\n{chunk.doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def format_history(chat_history: list[dict[str, Any]] | None, max_turns: int = 3) -> str:
    """Format the most recent conversation turns compactly."""
    if not chat_history:
        return "None"
    recent = chat_history[-max_turns:]
    lines: list[str] = []
    for turn in recent:
        user_msg = str(turn.get("user", "")).strip()
        bot_msg = str(turn.get("bot", "")).strip()
        if user_msg:
            lines.append(f"User: {user_msg}")
        if bot_msg:
            lines.append(f"Assistant: {bot_msg}")
    return "\n".join(lines) if lines else "None"


def build_prompt(
    user_query: str,
    chunks: list[RetrievedChunk],
    chat_history: list[dict[str, Any]] | None = None,
) -> str:
    """Build the grounded RAG prompt."""
    context = format_context(chunks)
    history = format_history(chat_history)
    return (
        f"{SYSTEM_PROMPT}\n"
        f"Recent conversation:\n{history}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {user_query}\n\n"
        f"Answer:"
    )


def generate_answer(
    user_query: str,
    chunks: list[RetrievedChunk],
    config: RAGConfig,
    chat_history: list[dict[str, Any]] | None = None,
    llm: Any | None = None,
) -> tuple[str, float]:
    """Generate a grounded answer non-streaming; returns (answer_text, generation_ms)."""
    if not chunks:
        return "I couldn't find any relevant information in the uploaded documents.", 0.0

    prompt = build_prompt(user_query, chunks, chat_history)
    client = llm or build_llm(config)
    with Timer() as timer:
        answer = str(client.invoke(prompt)).strip()
    return answer, timer.elapsed_ms


def stream_answer(
    user_query: str,
    chunks: list[RetrievedChunk],
    config: RAGConfig,
    chat_history: list[dict[str, Any]] | None = None,
    llm: Any | None = None,
) -> Iterator[str]:
    """Yield answer tokens incrementally for Streamlit's st.write_stream."""
    if not chunks:
        yield "I couldn't find any relevant information in the uploaded documents."
        return

    prompt = build_prompt(user_query, chunks, chat_history)
    client = llm or build_llm(config)
    for token in client.stream(prompt):
        yield str(token)
