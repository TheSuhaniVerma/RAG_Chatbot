"""Reproducible local RAG retrieval benchmark (zero paid APIs, Ollama-only).

Compares Dense (FAISS) vs. Hybrid (FAISS + BM25 via RRF) across chunk sizes on
the bundled sample corpus and golden question set, saving results to eval/results.json.

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --top-k 3 --include-generation
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from module.config import RAGConfig  # noqa: E402
from module.document_processor import (  # noqa: E402
    RawDocumentFile,
    build_index_from_files,
    get_embeddings,
)
from module.generator import generate_answer  # noqa: E402
from module.retriever import retrieve  # noqa: E402


def _chunk_matches(doc_source: str, doc_text: str, expected_source: str, keywords: list[str]) -> bool:
    if doc_source != expected_source:
        return False
    lowered = doc_text.lower()
    return all(kw.lower() in lowered for kw in keywords)


def _source_matches(doc_source: str, expected_source: str) -> bool:
    return doc_source == expected_source


def evaluate_config(
    raw_files: list[RawDocumentFile],
    questions: list[dict[str, Any]],
    config: RAGConfig,
    embeddings: Any,
    top_k: int,
    modes: tuple[str, ...] = ("dense", "hybrid"),
    include_generation: bool = False,
) -> list[dict[str, Any]]:
    """Build index once per chunk config and evaluate each retrieval mode."""
    ingestion = build_index_from_files(raw_files, config, embeddings=embeddings, persist=False)
    if ingestion.vectorstore is None:
        raise RuntimeError(f"Failed to index sample docs: {ingestion.warnings}")

    chunk_count = int(ingestion.vectorstore.index.ntotal)
    summaries: list[dict[str, Any]] = []

    for mode in modes:
        source_hits = 0
        exact_hits = 0
        mrr_source_sum = 0.0
        mrr_exact_sum = 0.0
        latencies_ms: list[float] = []
        gen_latencies_ms: list[float] = []
        per_question: list[dict[str, Any]] = []

        for item in questions:
            chunks, ret_ms, _ = retrieve(
                item["question"],
                ingestion.vectorstore,
                embeddings,
                config,
                mode=mode,
                top_k=top_k,
            )
            latencies_ms.append(ret_ms)

            expected_source = item["expected_source"]
            keywords = item.get("expected_keywords", [])

            source_rank = None
            exact_rank = None
            for chunk in chunks:
                src = str(chunk.doc.metadata.get("source", ""))
                if source_rank is None and _source_matches(src, expected_source):
                    source_rank = chunk.rank
                if exact_rank is None and _chunk_matches(src, chunk.doc.page_content, expected_source, keywords):
                    exact_rank = chunk.rank

            if source_rank is not None:
                source_hits += 1
                mrr_source_sum += 1.0 / source_rank
            if exact_rank is not None:
                exact_hits += 1
                mrr_exact_sum += 1.0 / exact_rank

            row: dict[str, Any] = {
                "id": item["id"],
                "source_rank": source_rank,
                "exact_rank": exact_rank,
                "retrieval_ms": round(ret_ms, 2),
            }

            if include_generation and item["id"] in {"q01", "q02", "q14"}:
                answer, gen_ms = generate_answer(item["question"], chunks, config)
                gen_latencies_ms.append(gen_ms)
                row["generation_ms"] = round(gen_ms, 1)
                row["answer_preview"] = answer[:180]

            per_question.append(row)

        n = len(questions)
        summary: dict[str, Any] = {
            "label": f"{mode.title()} | chunk={config.chunk_size}/{config.chunk_overlap}",
            "mode": mode,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "chunk_count": chunk_count,
            "top_k": top_k,
            "num_questions": n,
            "source_hit_at_k": round(source_hits / n, 4),
            "exact_hit_at_k": round(exact_hits / n, 4),
            "mrr_source": round(mrr_source_sum / n, 4),
            "mrr_exact": round(mrr_exact_sum / n, 4),
            "avg_retrieval_ms": round(statistics.mean(latencies_ms), 2),
            "p95_retrieval_ms": round(sorted(latencies_ms)[min(n - 1, int(n * 0.95))], 2),
            "per_question": per_question,
        }
        if gen_latencies_ms:
            summary["avg_generation_ms"] = round(statistics.mean(gen_latencies_ms), 1)
        summaries.append(summary)

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible DocuMind RAG benchmarks.")
    parser.add_argument("--top-k", type=int, default=3, help="Top-k chunks to evaluate (default: 3).")
    parser.add_argument("--sample-dir", type=Path, default=ROOT_DIR / "sample_docs")
    parser.add_argument("--questions", type=Path, default=ROOT_DIR / "eval" / "questions.json")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "eval" / "results.json")
    parser.add_argument(
        "--include-generation",
        action="store_true",
        help="Also time end-to-end Ollama answer generation on 3 sample queries.",
    )
    args = parser.parse_args()

    doc_paths = sorted(p for p in args.sample_dir.iterdir() if p.suffix.lower() in {".md", ".txt", ".pdf"})
    raw_files = [RawDocumentFile.from_path(p) for p in doc_paths]
    questions = json.loads(args.questions.read_text(encoding="utf-8"))

    base_config = RAGConfig()
    embeddings = get_embeddings(base_config)

    chunk_configs = [
        (400, 60),
        (800, 120),
        (1400, 200),
    ]

    all_runs: list[dict[str, Any]] = []
    for chunk_size, chunk_overlap in chunk_configs:
        cfg = RAGConfig(
            ollama_base_url=base_config.ollama_base_url,
            llm_model=base_config.llm_model,
            embed_model=base_config.embed_model,
            temperature=base_config.temperature,
            seed=base_config.seed,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=args.top_k,
        )
        print(f"Evaluating chunk_size={chunk_size}, overlap={chunk_overlap}...")
        runs = evaluate_config(
            raw_files,
            questions,
            cfg,
            embeddings,
            top_k=args.top_k,
            include_generation=(args.include_generation and chunk_size == 800),
        )
        all_runs.extend(runs)

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embed_model": base_config.embed_model,
        "llm_model": base_config.llm_model,
        "seed": base_config.seed,
        "top_k": args.top_k,
        "corpus": [f.name for f in raw_files],
        "num_questions": len(questions),
        "runs": all_runs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== DocuMind Reproducible Benchmark Summary ===")
    print(f"{'Configuration':<28} {'Chunks':>6} {'ExactHit@' + str(args.top_k):>10} {'MRR(Exact)':>11} {'AvgRet(ms)':>11}")
    print("-" * 72)
    for run in all_runs:
        print(
            f"{run['label']:<28} {run['chunk_count']:>6} "
            f"{run['exact_hit_at_k'] * 100:>9.1f}% "
            f"{run['mrr_exact']:>11.3f} "
            f"{run['avg_retrieval_ms']:>11.1f}"
        )
    print(f"\nSaved full results to {args.output}")


if __name__ == "__main__":
    main()
