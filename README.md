<p align="center">
  <img src="assets/logo.png" alt="DocuMind Logo" width="150">
</p>

<h1 align="center">DocuMind — Local, Reproducible Hybrid RAG Assistant</h1>

<p align="center">
  Chat with your PDF, TXT, and Markdown documents completely locally with <b>Ollama</b>, <b>FAISS</b>, and <b>BM25</b> — zero paid APIs, zero PyTorch, full retrieval transparency, and built-in visualizations.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/LLM-Ollama%20llama3.2-1A1A1A" alt="Ollama llama3.2">
  <img src="https://img.shields.io/badge/Embeddings-nomic--embed--text-4B5563" alt="nomic-embed-text">
  <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
</p>

---

## Why DocuMind?

Most local RAG demos are black boxes: slow LLM re-ranking, hardcoded parameters, no citations, and no way to tell why an answer was good or bad. **DocuMind** stays simple and zero-cost (Ollama-only, no external vector DB server, no PyTorch) while adding the engineering pieces that make RAG **trustworthy, reproducible, and easy to inspect**:

- **Hybrid Retrieval (FAISS + BM25 via RRF)**: Combines dense semantic search (`nomic-embed-text`) with pure-Python lexical BM25 (`rank-bm25`) fused with Reciprocal Rank Fusion (`rrf_k = 60`) — replacing the original 5-call `LLMChainExtractor` bottleneck.
- **Reproducible by Default**: Centralized config (`.env`), deterministic generation (`temperature = 0.0`, `seed = 42` passed to Ollama `options`), and a SHA-256 `manifest.json` beside FAISS that skips duplicate files and automatically rebuilds when `embed_model`, `chunk_size`, or `chunk_overlap` change.
- **Built-in RAG Inspector**:
  - **2D Embedding Space (PCA)** — plotted directly from vectors stored in FAISS (`index.reconstruct`, zero re-embedding calls, CPU-only scikit-learn PCA), highlighting **Document Chunks**, **Retrieved Chunks**, and **Your Query**.
  - **Retrieval Score Breakdown** — dense cosine similarity, BM25 score, RRF score, and retrieval/generation latency per query.
  - **Chunk Distribution** — per-document chunk counts, length histogram, full chunk table, and live `manifest.json`.
- **Grounded Streaming Chat**: Streams responses via `st.write_stream`, formats inline `[filename, p.X]` citations, expands source snippets under every reply, and handles short pronoun-led follow-up questions without extra LLM calls.
- **One-Click Demo**: Includes bundled `sample_docs/` (**Load Samples** button) so you can test Chat + Inspector + Benchmarks immediately.

---

## Architecture

```mermaid
flowchart LR
    U["Upload PDF / TXT / MD"] --> P["document_processor.py<br/>Sanitize + SHA-256 + Split"]
    P --> E["OllamaEmbeddings<br/>nomic-embed-text"]
    E --> F["FAISS Index + manifest.json"]
    Q["User Query"] --> R["retriever.py<br/>Dense FAISS + BM25 (RRF)"]
    F --> R
    R --> G["generator.py<br/>OllamaLLM (llama3.2, seed=42)"]
    R --> V["visualizer.py<br/>2D PCA + Score Trace"]
    G --> UI["Streamlit UI<br/>Streaming Chat + Citations"]
    V --> UI
```

---

## Reproducible Benchmarks (Local, Zero API Cost)

Measured locally using `nomic-embed-text` on the bundled corpus (`sample_docs/`: 2 docs, 18 golden questions across conceptual and exact-identifier queries, `top_k=3`, `seed=42`). Full per-question output is saved in [`eval/results.json`](eval/results.json).

| Configuration | Chunks | Exact Hit@3 | MRR (Exact) | Avg Retrieval (ms) |
|---|---:|---:|---:|---:|
| Dense \| `chunk=400/60` | 31 | 88.9% | 0.796 | 33.0 |
| **Hybrid \| `chunk=400/60`** | **31** | **94.4%** | **0.852** | **31.9** |
| Dense \| `chunk=800/120` | 12 | 94.4% | 0.944 | 33.2 |
| **Hybrid \| `chunk=800/120`** | **12** | **100.0%** | **0.907** | **35.5** |
| Dense \| `chunk=1400/200` | 8 | 100.0% | 0.944 | 28.5 |
| **Hybrid \| `chunk=1400/200`** | **8** | **100.0%** | **0.972** | **34.6** |

> *Note:* Because the bundled sample corpus is intentionally compact (2 technical guides) for fast local reproduction, treat these numbers as a reproducible baseline and regression check — swap in your own docs and golden JSON set under `eval/` to benchmark domain data.

Reproduce anytime with:

```bash
python -m eval.run_eval --top-k 3
```

---

## Quickstart

### Prerequisites
- [Ollama](https://ollama.ai) installed and running locally
- Pull both default models once:
  ```bash
  ollama pull nomic-embed-text
  ollama pull llama3.2
  ```

### Option 1: Docker Compose (Recommended)
`docker-compose.yml` configures `OLLAMA_BASE_URL=http://host.docker.internal:11434` with `host-gateway` so the container reaches Ollama running on Windows, macOS, or Linux:

```bash
git clone https://github.com/TheSuhaniVerma/RAG_Chatbot.git
cd RAG_Chatbot
docker compose up --build
```

Open **http://localhost:8501**.

### Option 2: Local Python
```bash
git clone https://github.com/TheSuhaniVerma/RAG_Chatbot.git
cd RAG_Chatbot
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: customize models, seed, or chunk settings
streamlit run app.py
```

---

## Testing & CI

Tests run fully offline with deterministic fake embeddings and a mock LLM — no Ollama or network required:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

GitHub Actions (`.github/workflows/ci.yml`) runs both `ruff` and `pytest` on every push and pull request.

---

## Project Structure

```text
RAG_Chatbot/
├── app.py                        # Streamlit UI (Chat, RAG Inspector, Benchmarks, About)
├── module/
│   ├── config.py                 # Env-driven typed RAGConfig dataclass
│   ├── document_processor.py     # Safe PDF/TXT/MD loading, SHA-256 manifest, incremental FAISS
│   ├── retriever.py              # Dense (FAISS) + Hybrid (BM25 + RRF) retrieval & scoring
│   ├── generator.py              # langchain-ollama streaming, seed/temp binding, citations
│   ├── visualizer.py             # CPU-only 2D PCA projection & chunk stats helpers
│   └── utilities.py              # Hashing, filename sanitization, timer, Ollama health check
├── sample_docs/                  # Bundled guides for one-click demo & benchmarks
├── eval/
│   ├── questions.json            # 18 golden questions (semantic + exact-identifier mix)
│   ├── run_eval.py               # Reproducible benchmark CLI (Hit@k, MRR, latency)
│   └── results.json              # Measured local benchmark results
├── tests/
│   └── test_rag_pipeline.py      # Offline pytest unit suite
├── assets/                       # Optimized DocuMind logo & icon
├── docs/Documentation.pdf        # Original project report
├── .github/workflows/ci.yml      # Ruff + pytest CI
├── Dockerfile                    # Non-root slim container with healthcheck
├── docker-compose.yml            # Connects cleanly to host Ollama
├── .env.example                  # Documented config overrides
├── pyproject.toml                # Ruff & pytest configuration
├── requirements.txt              # Direct runtime dependencies only (no PyTorch)
└── LICENSE                       # MIT License
```

---

## Configuration (`.env`)

All defaults live in `.env.example`:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (overridden automatically in Docker Compose) |
| `LLM_MODEL` | `llama3.2` | Local generation model |
| `EMBED_MODEL` | `nomic-embed-text` | Local embedding model |
| `TEMPERATURE` | `0.0` | Lower = more deterministic answers |
| `SEED` | `42` | Random seed forwarded via Ollama `options` |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `120` | Overlap between adjacent chunks |
| `TOP_K` | `4` | Chunks retrieved per question |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` (FAISS + BM25 RRF) or `dense` |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |

---

## Contributors

- **Suhani Verma** — Core RAG pipeline, embeddings, hybrid BM25 + FAISS retrieval, reproducibility manifest, visualization helpers, evaluation harness, tests & CI
- **Arya Jha** — Original Streamlit interface design & initial Docker workflow
- **Ria Kumari** — Original project documentation, user manual & initial repository organization

---

## License

Licensed under the [MIT License](LICENSE).
