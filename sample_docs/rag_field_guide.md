# Practical RAG Engineering Field Guide

## What Is Retrieval-Augmented Generation?
Retrieval-Augmented Generation (RAG) was popularized by Lewis et al. (Facebook AI Research, 2020) as a hybrid architecture that pairs a non-parametric document retriever with a parametric sequence generator. Instead of relying solely on knowledge frozen inside model weights, the system fetches relevant passages from an external corpus at query time and places them in the prompt. This reduces hallucinations, keeps knowledge up to date, and allows traceable citations.

## Chunking Trade-offs
Document chunking balances semantic completeness against retrieval precision:
- **Small chunks (250 to 400 characters)** capture exact facts cleanly but can split explanations across boundaries and miss surrounding context.
- **Medium chunks (600 to 1000 characters)** with 10 to 15 percent overlap usually offer the best default balance for prose, manuals, and technical documentation.
- **Large chunks (1500 to 2500 characters)** preserve broad narrative flow but dilute vector embeddings with unrelated sentences and consume more prompt context tokens on small local LLMs.

Using recursive separators (`["\n\n", "\n", ". ", " ", ""]`) keeps paragraphs and sentences intact whenever possible before falling back to hard character splits.

## Dense vs. Sparse Retrieval
Dense vector retrieval maps text into continuous embeddings so paraphrases and conceptually similar queries still match even when they share no words. However, dense models can underperform on rare proper nouns, serial numbers, SKU codes, and exact CLI flags.

Sparse lexical retrieval such as BM25 scores documents using term frequency, inverse document frequency, and document length normalization. BM25 excels on exact token matches and rare identifiers, though it misses synonyms and paraphrases. Combining dense search with BM25 yields higher recall across mixed real-world questions.

## Evaluating Retrieval Without Paid Judge LLMs
Teams often assume RAG evaluation requires expensive cloud LLM judges. For retrieval quality, deterministic ranking metrics need zero LLM calls and remain perfectly reproducible:
- **Hit Rate@k (Recall@k)**: Fraction of evaluation questions where at least one expected source document appears within the top `k` retrieved chunks.
- **Mean Reciprocal Rank (MRR)**: Average of `1 / rank` of the first relevant chunk across all questions. A relevant hit at rank 1 scores `1.0`, rank 2 scores `0.5`, rank 4 scores `0.25`, and a miss scores `0.0`.
- **Retrieval Latency (ms)**: Wall-clock time covering query embedding, vector search, optional BM25 scoring, and rank fusion.

Keeping a versioned JSON evaluation set of 15 to 50 representative questions allows fair side-by-side comparisons whenever chunk sizes, overlap, or retrieval strategies change.

## Reducing Hallucinations in Local Small Models
Smaller local models such as 3B-parameter instruction models perform best when prompts are explicit and unambiguous. Three reliable practices are:
1. Preserve formatting inside retrieved context (avoid stripping newlines from bullet lists, code blocks, or tables).
2. Avoid contradictory instructions — explicitly tell the model to return a fixed fallback phrase when context lacks the answer.
3. Require inline citations formatted as `[filename, p.X]` so users can verify every claim directly against source excerpts.

## Privacy and Cost Benefits of Local Inference
Running local inference eliminates per-token billing, prevents confidential documents from leaving the user's device, and continues functioning offline once model weights are downloaded. For personal knowledge bases, student research notes, and internal prototyping, local CPU/consumer-GPU stacks offer predictable performance with zero recurring cloud charges.
