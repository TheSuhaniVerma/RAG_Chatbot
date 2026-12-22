# DocuMind Architecture & Setup Guide

## Overview
DocuMind is a local-first Retrieval-Augmented Generation (RAG) assistant designed to run completely on consumer hardware with zero paid API costs. All embeddings and language model inference are executed locally through Ollama, while vector indexing uses FAISS on CPU without requiring PyTorch.

## Core Components
- **Embedding Model**: `nomic-embed-text` served by Ollama converts document chunks and user queries into dense semantic vectors.
- **Language Model**: `llama3.2` served by Ollama generates grounded responses using temperature `0.0` and a fixed random seed `42` for reproducible output.
- **Vector Store**: FAISS (`faiss-cpu`) stores chunk embeddings locally under `vectorstore_data/` alongside `index.pkl` and `manifest.json`.
- **Lexical Index**: Pure-Python BM25 (`rank-bm25`) complements dense vectors for exact identifiers, acronyms, error codes, and model names.
- **User Interface**: Streamlit provides four tabs: Chat, RAG Inspector, Benchmarks, and About & Setup.

## Reproducibility Controls
Every index directory contains a `manifest.json` file recording the SHA-256 hash of each source document, the embedding model name, `chunk_size` (default `800`), `chunk_overlap` (default `120`), creation timestamp, and total chunk count. If an unchanged file is re-uploaded, DocuMind skips re-embedding it based on its SHA-256 digest. If `embed_model`, `chunk_size`, or `chunk_overlap` changes, DocuMind automatically rebuilds the index so vectors from incompatible configurations are never mixed.

## Retrieval Fusion Formula
In hybrid mode, DocuMind retrieves top candidates from both FAISS dense cosine similarity and BM25 term matching. Rankings are merged using Reciprocal Rank Fusion (RRF) with smoothing constant `rrf_k = 60`:

`RRF_score(d) = sum(1 / (rrf_k + rank_i(d)))`

This avoids needing to calibrate incompatible raw score scales between cosine similarity and BM25. Only BM25 candidates with a strictly positive lexical score contribute to the fusion.

## Docker Networking Notes
When DocuMind runs inside Docker while Ollama runs on the host machine, `localhost:11434` inside the container refers to the container itself rather than the host. DocuMind's `docker-compose.yml` sets `OLLAMA_BASE_URL=http://host.docker.internal:11434` and adds `extra_hosts: host.docker.internal:host-gateway` so Linux, macOS, and Windows hosts all connect cleanly. The container runs as the non-root user `appuser` on port `8501` and exposes a healthcheck against `/_stcore/health`.

## Reference Error Codes
- `DM-101`: Ollama server unreachable at the configured `OLLAMA_BASE_URL`. Start Ollama with `ollama serve`.
- `DM-204`: Required model missing locally. Run `ollama pull nomic-embed-text` or `ollama pull llama3.2`.
- `DM-309`: Uploaded file produced zero extractable text chunks (for example, a scanned image-only PDF without OCR).
- `DM-412`: Index manifest mismatch detected after changing `chunk_size`, `chunk_overlap`, or `embed_model`; rebuild triggered automatically.

## Visualization Design
To keep dependencies lightweight and CPU-friendly, DocuMind visualizes the vector space by calling `vectorstore.index.reconstruct(idx)` directly on the stored FAISS matrix — zero extra embedding calls are required. It then runs scikit-learn 2D PCA (`random_state=42`) to plot document chunks, highlight retrieved chunks, and show the user's latest query vector on the same scatter plot.
