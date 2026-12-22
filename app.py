"""DocuMind — Local-first, reproducible RAG assistant powered by Ollama, FAISS, and BM25."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from module.config import RAGConfig
from module.document_processor import (
    RawDocumentFile,
    build_or_update_index,
    get_embeddings,
    index_exists,
    load_manifest,
    load_vectorstore,
    remove_document_from_index,
)
from module.generator import build_llm, contextualize_query, stream_answer
from module.retriever import RetrievedChunk, retrieve
from module.utilities import check_ollama_status, clear_folder
from module.visualizer import (
    build_chunk_stats_df,
    build_retrieval_scores_df,
    compute_pca_projection,
)

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo.png"
ICON_PATH = BASE_DIR / "assets" / "no_text.png"
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"
EVAL_RESULTS_PATH = BASE_DIR / "eval" / "results.json"

st.set_page_config(
    page_title="DocuMind — Local RAG Assistant",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, non-fragile theme polish matching DocuMind's warm parchment + charcoal identity.
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F7F1E8;
        color: #1A1A1A;
    }
    [data-testid="stSidebar"] {
        background-color: #1E1E1E;
        color: #F7F1E8;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #F7F1E8;
    }
    [data-testid="stSidebar"] .stButton > button {
        background-color: #F7F1E8;
        color: #1A1A1A;
        border: 1px solid #F7F1E8;
        border-radius: 8px;
        font-weight: 600;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #E2D6C3;
        color: #1A1A1A;
    }
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] select {
        color: #1A1A1A;
    }
    .documind-subtitle {
        color: #4A4A4A;
        font-size: 1.02rem;
        margin-top: -0.6rem;
        margin-bottom: 1rem;
    }
    .documind-meta {
        color: #555555;
        font-size: 0.85rem;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=15, show_spinner=False)
def cached_ollama_status(base_url: str, llm_model: str, embed_model: str) -> dict[str, Any]:
    return check_ollama_status(base_url, [embed_model, llm_model])


@st.cache_data(show_spinner=False)
def load_eval_report(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _init_session_state(base_config: RAGConfig) -> None:
    defaults: dict[str, Any] = {
        "vectorstore": None,
        "manifest": None,
        "chat_history": [],
        "last_trace": None,
        "loaded_from_disk": False,
        "chunk_size": base_config.chunk_size,
        "chunk_overlap": base_config.chunk_overlap,
        "top_k": base_config.top_k,
        "temperature": base_config.temperature,
        "seed": base_config.seed,
        "retrieval_mode": base_config.retrieval_mode,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _try_autoload_index(base_config: RAGConfig) -> None:
    """Load an existing persisted local index once per session if compatible."""
    if st.session_state.loaded_from_disk:
        return
    st.session_state.loaded_from_disk = True
    if st.session_state.vectorstore is not None:
        return
    if not index_exists(base_config.vectorstore_dir):
        return
    manifest = load_manifest(base_config.vectorstore_dir)
    if not manifest:
        return
    try:
        embeddings = get_embeddings(base_config)
        st.session_state.vectorstore = load_vectorstore(base_config.vectorstore_dir, embeddings)
        st.session_state.manifest = manifest
        st.session_state.chunk_size = int(manifest.get("chunk_size", base_config.chunk_size))
        st.session_state.chunk_overlap = int(manifest.get("chunk_overlap", base_config.chunk_overlap))
    except Exception as exc:
        st.warning(f"Could not load existing local index: {exc}")


def _ingest_files(raw_files: list[RawDocumentFile], config: RAGConfig) -> None:
    embeddings = get_embeddings(config)
    with st.spinner("Embedding and indexing documents locally via Ollama..."):
        result = build_or_update_index(
            raw_files,
            config,
            embeddings=embeddings,
            existing_vectorstore=st.session_state.vectorstore,
            existing_manifest=st.session_state.manifest,
            persist=True,
        )

    for warn in result.warnings:
        st.warning(warn)

    if result.vectorstore is None:
        st.error("No readable text chunks were produced from those files.")
        return

    st.session_state.vectorstore = result.vectorstore
    st.session_state.manifest = result.manifest

    if result.rebuilt:
        st.toast(f"Index built with {len(result.added_files)} file(s).", icon="✅")
    elif result.added_files:
        st.toast(
            f"Added {len(result.added_files)} file(s); skipped {len(result.skipped_files)} unchanged.",
            icon="✅",
        )
    elif result.skipped_files:
        st.toast("All selected files are already indexed (SHA-256 match).", icon="ℹ️")


def _render_sources_expander(
    chunks: list[dict[str, Any]],
    retrieval_ms: float | None = None,
    generation_ms: float | None = None,
    mode: str | None = None,
) -> None:
    if not chunks:
        return
    timing_parts: list[str] = []
    if mode:
        timing_parts.append(f"Mode: {mode.title()}")
    if retrieval_ms is not None:
        timing_parts.append(f"Retrieval: {retrieval_ms:.1f} ms")
    if generation_ms is not None:
        timing_parts.append(f"Generation: {generation_ms / 1000:.2f} s")

    header = f"Sources & Retrieval Trace ({len(chunks)} chunks)"
    with st.expander(header, expanded=False):
        if timing_parts:
            st.caption(" · ".join(timing_parts))
        for item in chunks:
            score_bits = [f"dense cosine: `{item['dense_score']:.3f}`"]
            if item.get("bm25_score") is not None:
                score_bits.append(f"BM25: `{item['bm25_score']:.2f}`")
                score_bits.append(f"RRF: `{item['combined_score']:.4f}`")
            st.markdown(
                f"**#{item['rank']} {item['source']} (p.{item['page']})** — "
                + " · ".join(score_bits)
            )
            st.code(item["content"], language=None)


def _serialize_chunks(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for chunk in chunks:
        serialized.append(
            {
                "rank": chunk.rank,
                "faiss_index": chunk.faiss_index,
                "source": chunk.doc.metadata.get("source", "unknown"),
                "page": int(chunk.doc.metadata.get("page", 1)),
                "dense_score": chunk.dense_score,
                "bm25_score": chunk.bm25_score,
                "combined_score": chunk.combined_score,
                "content": chunk.doc.page_content,
            }
        )
    return serialized


def _render_sidebar(base_config: RAGConfig) -> tuple[RAGConfig, list[Any] | None, bool, bool]:
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=165)

        st.markdown("### Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or Markdown files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        col_idx, col_sample = st.columns(2)
        with col_idx:
            index_clicked = st.button("Index Files", width="stretch", disabled=not uploaded_files)
        with col_sample:
            load_samples_clicked = st.button("Load Samples", width="stretch")

        # Indexed document list with per-file removal
        manifest = st.session_state.manifest
        if manifest and manifest.get("files"):
            st.markdown("#### Indexed Library")
            for fname, meta in manifest["files"].items():
                doc_col, del_col = st.columns([4, 1])
                with doc_col:
                    st.caption(f"📄 `{fname}` ({meta.get('chunks', 0)} chunks)")
                with del_col:
                    if st.button("✕", key=f"rm_{fname}", help=f"Remove {fname}"):
                        cfg = _current_config(base_config)
                        new_vs, new_manifest = remove_document_from_index(
                            fname,
                            st.session_state.vectorstore,
                            st.session_state.manifest,
                            cfg,
                            embeddings=get_embeddings(cfg),
                            persist=True,
                        )
                        st.session_state.vectorstore = new_vs
                        st.session_state.manifest = new_manifest
                        st.session_state.last_trace = None
                        st.toast(f"Removed {fname}", icon="🗑️")
                        st.rerun()

        st.divider()
        st.markdown("### Retrieval & Reproducibility")

        mode_label = st.radio(
            "Retrieval mode",
            options=["hybrid", "dense"],
            format_func=lambda m: "Hybrid (FAISS + BM25)" if m == "hybrid" else "Dense (FAISS only)",
            key="retrieval_mode",
        )
        top_k = st.slider("Top-K chunks", min_value=1, max_value=10, key="top_k")

        with st.expander("Advanced parameters", expanded=False):
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="temperature",
            )
            seed = st.number_input("Seed", min_value=0, max_value=999999, key="seed")
            chunk_size = st.slider(
                "Chunk size (chars)",
                min_value=300,
                max_value=2000,
                step=100,
                key="chunk_size",
            )
            max_overlap = max(0, chunk_size - 100)
            if int(st.session_state.chunk_overlap) > max_overlap:
                st.session_state.chunk_overlap = max_overlap
            chunk_overlap = st.slider(
                "Chunk overlap (chars)",
                min_value=0,
                max_value=min(500, max_overlap),
                step=20,
                key="chunk_overlap",
            )

        st.divider()
        c_reset, c_clear = st.columns(2)
        with c_reset:
            if st.button("Reset Chat", width="stretch"):
                st.session_state.chat_history = []
                st.session_state.last_trace = None
                st.toast("Chat history cleared.", icon="🧹")
        with c_clear:
            if st.button("Clear Index", width="stretch"):
                clear_folder(base_config.vectorstore_dir)
                st.session_state.vectorstore = None
                st.session_state.manifest = None
                st.session_state.last_trace = None
                st.toast("Local vector index cleared.", icon="🗑️")

        # Live Ollama status badge
        status = cached_ollama_status(base_config.ollama_base_url, base_config.llm_model, base_config.embed_model)
        st.divider()
        if status["reachable"] and not status["missing_models"]:
            st.success(f"Ollama ready · `{base_config.llm_model}` + `{base_config.embed_model}`")
        elif status["reachable"]:
            missing = ", ".join(status["missing_models"])
            st.warning(f"Missing Ollama model(s): `{missing}`")
        else:
            st.error(f"Ollama unreachable at `{base_config.ollama_base_url}`")

    config = RAGConfig(
        ollama_base_url=base_config.ollama_base_url,
        llm_model=base_config.llm_model,
        embed_model=base_config.embed_model,
        temperature=float(temperature),
        seed=int(seed),
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
        top_k=int(top_k),
        retrieval_mode=str(mode_label),
        rrf_k=base_config.rrf_k,
        vectorstore_dir=base_config.vectorstore_dir,
    )
    return config, uploaded_files, index_clicked, load_samples_clicked


def _current_config(base_config: RAGConfig) -> RAGConfig:
    chunk_size = int(st.session_state.chunk_size)
    overlap = min(int(st.session_state.chunk_overlap), max(0, chunk_size - 100))
    return RAGConfig(
        ollama_base_url=base_config.ollama_base_url,
        llm_model=base_config.llm_model,
        embed_model=base_config.embed_model,
        temperature=float(st.session_state.temperature),
        seed=int(st.session_state.seed),
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        top_k=int(st.session_state.top_k),
        retrieval_mode=str(st.session_state.retrieval_mode),
        rrf_k=base_config.rrf_k,
        vectorstore_dir=base_config.vectorstore_dir,
    )


def _render_chat_tab(config: RAGConfig) -> None:
    if st.session_state.vectorstore is None:
        st.info(
            "Upload PDF/TXT/MD files in the sidebar and click **Index Files**, "
            "or click **Load Samples** to try DocuMind immediately with bundled guides."
        )

    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["user"])
        with st.chat_message("assistant"):
            st.markdown(turn["bot"])
            _render_sources_expander(
                turn.get("sources", []),
                retrieval_ms=turn.get("retrieval_ms"),
                generation_ms=turn.get("generation_ms"),
                mode=turn.get("mode"),
            )

    user_query = st.chat_input("Ask a question about your documents...")
    if not user_query:
        return

    with st.chat_message("user"):
        st.write(user_query)

    if st.session_state.vectorstore is None:
        bot_reply = "Please upload and index a document first (or click **Load Samples** in the sidebar)."
        with st.chat_message("assistant"):
            st.write(bot_reply)
        st.session_state.chat_history.append({"user": user_query, "bot": bot_reply, "sources": []})
        return

    effective_query = contextualize_query(user_query, st.session_state.chat_history)
    embeddings = get_embeddings(config)

    try:
        chunks, retrieval_ms, q_vec = retrieve(
            effective_query,
            st.session_state.vectorstore,
            embeddings,
            config,
        )
        serialized = _serialize_chunks(chunks)

        with st.chat_message("assistant"):
            import time

            t0 = time.perf_counter()
            llm = build_llm(config)
            bot_reply = str(
                st.write_stream(
                    stream_answer(
                        user_query,
                        chunks,
                        config,
                        chat_history=st.session_state.chat_history,
                        llm=llm,
                    )
                )
            ).strip()
            generation_ms = (time.perf_counter() - t0) * 1000.0
            _render_sources_expander(
                serialized,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                mode=config.retrieval_mode,
            )

        st.session_state.last_trace = {
            "query": user_query,
            "effective_query": effective_query,
            "mode": config.retrieval_mode,
            "chunks": chunks,
            "query_vector": q_vec,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
        }
        st.session_state.chat_history.append(
            {
                "user": user_query,
                "bot": bot_reply,
                "sources": serialized,
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "mode": config.retrieval_mode,
            }
        )
    except Exception as exc:
        with st.chat_message("assistant"):
            st.error(f"Error querying Ollama: {exc}")


def _render_inspector_tab() -> None:
    vectorstore = st.session_state.vectorstore
    manifest = st.session_state.manifest

    if vectorstore is None or manifest is None:
        st.info("Index at least one document (or click **Load Samples**) to inspect chunks and embedding geometry.")
        return

    files_meta = manifest.get("files", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents", len(files_meta))
    m2.metric("Total Chunks", int(manifest.get("chunk_count", vectorstore.index.ntotal)))
    m3.metric("Chunk / Overlap", f"{manifest.get('chunk_size')} / {manifest.get('chunk_overlap')}")
    m4.metric("Embed Model", str(manifest.get("embed_model", "")))

    trace = st.session_state.last_trace
    st.subheader("2D Embedding Space (PCA)")
    st.caption(
        "Projected directly from vectors stored inside FAISS using CPU-only scikit-learn PCA "
        "(zero re-embedding calls, zero PyTorch)."
    )

    pca_df, (var1, var2) = compute_pca_projection(
        vectorstore,
        query_vector=trace["query_vector"] if trace else None,
        retrieved_indices={c.faiss_index for c in trace["chunks"]} if trace else None,
        query_text=trace["query"] if trace else None,
    )

    if not pca_df.empty:
        chart = (
            alt.Chart(pca_df)
            .mark_circle(opacity=0.88, stroke="#1A1A1A", strokeWidth=0.6)
            .encode(
                x=alt.X("x:Q", title=f"PC1 ({var1:.1f}% var)"),
                y=alt.Y("y:Q", title=f"PC2 ({var2:.1f}% var)"),
                color=alt.Color(
                    "role:N",
                    scale=alt.Scale(
                        domain=["Document Chunk", "Retrieved", "Query"],
                        range=["#6B7280", "#D97706", "#DC2626"],
                    ),
                    legend=alt.Legend(title="Point Type"),
                ),
                size=alt.Size("size:Q", legend=None),
                tooltip=["role", "label", "chunk_id", "preview"],
            )
            .properties(height=390)
            .interactive()
        )
        st.altair_chart(chart, width="stretch")

    if trace and trace["chunks"]:
        st.subheader("Latest Query Retrieval Scores")
        st.caption(
            f"Query: **{trace['query']}** · Mode: **{trace['mode'].title()}** · "
            f"Retrieval latency: **{trace['retrieval_ms']:.1f} ms**"
        )
        scores_df = build_retrieval_scores_df(trace["chunks"])
        score_col = "combined_score" if trace["mode"] == "hybrid" else "dense_cosine"
        score_title = "RRF Combined Score" if trace["mode"] == "hybrid" else "Dense Cosine Similarity"

        score_chart = (
            alt.Chart(scores_df)
            .mark_bar(color="#1A1A1A", cornerRadiusEnd=4)
            .encode(
                x=alt.X(f"{score_col}:Q", title=score_title),
                y=alt.Y("label:N", sort=None, title=None),
                tooltip=["label", "dense_cosine", "bm25", "combined_score"],
            )
            .properties(height=max(160, 42 * len(scores_df)))
        )
        st.altair_chart(score_chart, width="stretch")
        st.dataframe(scores_df[["rank", "source", "page", "dense_cosine", "bm25", "combined_score"]], width="stretch", hide_index=True)

    st.subheader("Chunk Distribution")
    stats_df = build_chunk_stats_df(vectorstore)
    c1, c2 = st.columns(2)
    with c1:
        doc_counts = stats_df.groupby("source", as_index=False).size().rename(columns={"size": "chunks"})
        bar = (
            alt.Chart(doc_counts)
            .mark_bar(color="#4B5563", cornerRadiusEnd=4)
            .encode(
                x=alt.X("chunks:Q", title="Chunks"),
                y=alt.Y("source:N", title="Document", sort="-x"),
                tooltip=["source", "chunks"],
            )
            .properties(height=220, title="Chunks per Document")
        )
        st.altair_chart(bar, width="stretch")
    with c2:
        hist = (
            alt.Chart(stats_df)
            .mark_bar(color="#B45309", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("char_count:Q", bin=alt.Bin(maxbins=15), title="Characters per Chunk"),
                y=alt.Y("count()", title="Chunk Count"),
                tooltip=["count()"],
            )
            .properties(height=220, title="Chunk Length Histogram")
        )
        st.altair_chart(hist, width="stretch")

    with st.expander("View Chunk Table & Index Manifest (Reproducibility)", expanded=False):
        st.dataframe(stats_df[["chunk_id", "source", "page", "char_count", "word_count", "preview"]], width="stretch", hide_index=True)
        st.json(manifest)


def _render_benchmarks_tab() -> None:
    report = load_eval_report(str(EVAL_RESULTS_PATH))
    if not report:
        st.info("No benchmark results found yet. Run `python -m eval.run_eval` to generate `eval/results.json`.")
        return

    st.subheader("Reproducible Local Retrieval Benchmark")
    st.caption(
        f"Measured locally on `{report['embed_model']}` · `top_k={report['top_k']}` · "
        f"`{report['num_questions']}` questions across `{len(report['corpus'])}` sample docs · "
        f"Generated `{report['generated_at']}`"
    )

    df = pd.DataFrame(
        [
            {
                "Configuration": r["label"],
                "Mode": r["mode"].title(),
                "Chunk Size": r["chunk_size"],
                "Chunks": r["chunk_count"],
                f"Source Hit@{report['top_k']}": r["source_hit_at_k"],
                f"Exact Hit@{report['top_k']}": r["exact_hit_at_k"],
                "MRR (Exact)": r["mrr_exact"],
                "Avg Retrieval (ms)": r["avg_retrieval_ms"],
                "P95 Retrieval (ms)": r["p95_retrieval_ms"],
            }
            for r in report["runs"]
        ]
    )

    st.dataframe(df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        hit_chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Configuration:N", sort=None, axis=alt.Axis(labelAngle=-25), title=None),
                y=alt.Y(f"Exact Hit@{report['top_k']}:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("Mode:N", scale=alt.Scale(domain=["Dense", "Hybrid"], range=["#6B7280", "#D97706"])),
                tooltip=["Configuration", f"Exact Hit@{report['top_k']}", "MRR (Exact)", "Avg Retrieval (ms)"],
            )
            .properties(height=280, title=f"Exact Hit@{report['top_k']} by Configuration")
        )
        st.altair_chart(hit_chart, width="stretch")
    with c2:
        mrr_chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Configuration:N", sort=None, axis=alt.Axis(labelAngle=-25), title=None),
                y=alt.Y("MRR (Exact):Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Mode:N", scale=alt.Scale(domain=["Dense", "Hybrid"], range=["#6B7280", "#D97706"])),
                tooltip=["Configuration", "MRR (Exact)", "Avg Retrieval (ms)", "P95 Retrieval (ms)"],
            )
            .properties(height=280, title="MRR (Exact) by Configuration")
        )
        st.altair_chart(mrr_chart, width="stretch")

    st.markdown("**Reproduce locally (zero API cost):**")
    st.code("python -m eval.run_eval", language="bash")


def _render_about_tab(config: RAGConfig) -> None:
    st.subheader("About DocuMind")
    st.markdown(
        """
        **DocuMind** is a lightweight, private, zero-cost Retrieval-Augmented Generation (RAG) assistant
        running entirely on your own machine using **Ollama**, **FAISS**, **BM25**, and **Streamlit** —
        with **no PyTorch** and **no paid API keys** required.

        #### Key Engineering Features
        - **Hybrid Retrieval (RRF)**: Combines dense cosine similarity (**FAISS** + Ollama `nomic-embed-text`) with pure-Python **BM25** (`rank-bm25`) for exact identifiers and error codes.
        - **Reproducible by Default**: Fixed seed (`seed=42`), deterministic temperature (`0.0`), centralized config (`.env`), and a SHA-256 `manifest.json` preventing duplicate embedding or mixed index configs.
        - **Transparent Visualizations**: Inline citations (`[file, p.X]`), per-chunk dense/BM25/RRF scores, retrieval + generation latency, and a CPU-only 2D PCA embedding map built directly from stored FAISS vectors.
        - **Reproducible Evaluation**: Built-in `eval/run_eval.py` benchmarks Hit@k, MRR, and latency without paid LLM judges.
        """
    )

    st.markdown("#### Current Runtime Configuration")
    st.json(config.to_dict())

    st.markdown("#### Contributors")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Suhani Verma**\n\nRAG pipeline, hybrid retrieval, eval harness, embeddings & generation")
    with c2:
        st.markdown("**Arya Jha**\n\nOriginal Streamlit UI design & Docker containerization")
    with c3:
        st.markdown("**Ria Kumari**\n\nOriginal documentation, user manual & repo organization")

    st.markdown("#### Quickstart")
    st.code(
        "ollama pull nomic-embed-text\n"
        "ollama pull llama3.2\n"
        "docker compose up --build\n"
        "# Open http://localhost:8501",
        language="bash",
    )


def main() -> None:
    base_config = RAGConfig()
    _init_session_state(base_config)
    _try_autoload_index(base_config)

    config, uploaded_files, index_clicked, load_samples_clicked = _render_sidebar(base_config)

    if index_clicked and uploaded_files:
        raw_files = [RawDocumentFile(name=f.name, data=f.getvalue()) for f in uploaded_files]
        _ingest_files(raw_files, config)
        st.rerun()

    if load_samples_clicked:
        sample_paths = sorted(p for p in SAMPLE_DOCS_DIR.iterdir() if p.suffix.lower() in {".md", ".txt", ".pdf"})
        if sample_paths:
            _ingest_files([RawDocumentFile.from_path(p) for p in sample_paths], config)
            st.rerun()
        else:
            st.warning("No sample documents found in `sample_docs/`.")

    st.title("DocuMind")
    st.markdown(
        "<div class='documind-subtitle'>Local-first, reproducible RAG assistant powered by "
        "<b>Ollama</b>, <b>FAISS</b> &amp; <b>BM25</b> — zero API cost, zero PyTorch.</div>",
        unsafe_allow_html=True,
    )

    tab_chat, tab_inspector, tab_bench, tab_about = st.tabs(
        ["💬 Chat", "🔍 RAG Inspector", "📊 Benchmarks", "ℹ️ About & Setup"]
    )
    with tab_chat:
        _render_chat_tab(config)
    with tab_inspector:
        _render_inspector_tab()
    with tab_bench:
        _render_benchmarks_tab()
    with tab_about:
        _render_about_tab(config)


if __name__ == "__main__":
    main()
