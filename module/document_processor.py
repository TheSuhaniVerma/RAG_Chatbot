"""Document ingestion, deterministic chunking, and manifest-tracked FAISS indexing."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from module.config import RAGConfig
from module.utilities import sanitize_filename, sha256_bytes

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")
INDEX_FILE = "index.faiss"
DOCSTORE_FILE = "index.pkl"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class RawDocumentFile:
    """In-memory representation of an uploaded or local document."""

    name: str
    data: bytes

    @classmethod
    def from_path(cls, path: str | Path) -> RawDocumentFile:
        p = Path(path)
        return cls(name=p.name, data=p.read_bytes())


@dataclass
class IngestionResult:
    """Summary returned after building or updating the vectorstore."""

    vectorstore: FAISS | None
    manifest: dict[str, Any]
    added_files: list[str]
    skipped_files: list[str]
    warnings: list[str]
    rebuilt: bool = False


def get_embeddings(config: RAGConfig) -> OllamaEmbeddings:
    """Create the configured Ollama embedding client (zero PyTorch required)."""
    return OllamaEmbeddings(model=config.embed_model, base_url=config.ollama_base_url)


def index_exists(vectorstore_dir: str | Path) -> bool:
    """Return True only when FAISS index, docstore, and manifest all exist on disk."""
    root = Path(vectorstore_dir)
    return (
        (root / INDEX_FILE).exists()
        and (root / DOCSTORE_FILE).exists()
        and (root / MANIFEST_FILE).exists()
    )


def load_manifest(vectorstore_dir: str | Path) -> dict[str, Any] | None:
    """Load manifest.json if present and valid JSON."""
    manifest_path = Path(vectorstore_dir) / MANIFEST_FILE
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _save_manifest(vectorstore_dir: str | Path, manifest: dict[str, Any]) -> None:
    root = Path(vectorstore_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _build_manifest(config: RAGConfig, files_meta: dict[str, dict[str, Any]], chunk_count: int) -> dict[str, Any]:
    return {
        **config.index_signature(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "chunk_count": chunk_count,
        "files": dict(sorted(files_meta.items())),
    }


def load_vectorstore(vectorstore_dir: str | Path, embeddings: Embeddings) -> FAISS:
    """Load a persisted local FAISS index. Only use with trusted local index files."""
    return FAISS.load_local(
        str(vectorstore_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def _load_single_file(raw_file: RawDocumentFile, temp_dir: Path) -> tuple[list[Document], str]:
    safe_name = sanitize_filename(raw_file.name)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}")

    temp_path = temp_dir / safe_name
    temp_path.write_bytes(raw_file.data)

    if ext == ".pdf":
        reader = PdfReader(str(temp_path), strict=False)
        if len(reader.pages) == 0:
            raise ValueError("Empty or unreadable PDF")
        loader = PyPDFLoader(str(temp_path))
        docs = loader.load()
        for doc in docs:
            # PyPDFLoader stores 0-indexed page numbers; display 1-indexed for citations.
            page_idx = doc.metadata.get("page", 0)
            doc.metadata["page"] = int(page_idx) + 1
    else:
        loader = TextLoader(str(temp_path), encoding="utf-8", autodetect_encoding=True)
        docs = loader.load()
        for doc in docs:
            doc.metadata["page"] = 1

    cleaned_docs: list[Document] = []
    for doc in docs:
        text = (doc.page_content or "").strip()
        if not text:
            continue
        doc.page_content = text
        doc.metadata["source"] = safe_name
        cleaned_docs.append(doc)

    if not cleaned_docs:
        raise ValueError("No extractable text found in document")

    return cleaned_docs, safe_name


def split_raw_files(
    raw_files: list[RawDocumentFile],
    config: RAGConfig,
) -> tuple[list[Document], dict[str, dict[str, Any]], list[str]]:
    """Parse and deterministically chunk raw files with rich source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []
    files_meta: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        temp_dir = Path(tmp)
        for raw_file in raw_files:
            file_hash = sha256_bytes(raw_file.data)
            try:
                docs, safe_name = _load_single_file(raw_file, temp_dir)
            except Exception as exc:
                warnings.append(f"Skipped {raw_file.name}: {exc}")
                continue

            chunks = splitter.split_documents(docs)
            if not chunks:
                warnings.append(f"Skipped {raw_file.name}: produced zero text chunks.")
                continue

            pages = sorted({int(d.metadata.get("page", 1)) for d in docs})
            for idx, chunk in enumerate(chunks):
                chunk.metadata["source"] = safe_name
                chunk.metadata["file_hash"] = file_hash
                chunk.metadata["page"] = int(chunk.metadata.get("page", 1))
                chunk.metadata["chunk_id"] = f"{file_hash[:8]}_{idx}"
                chunk.metadata["char_count"] = len(chunk.page_content)

            all_chunks.extend(chunks)
            files_meta[safe_name] = {
                "sha256": file_hash,
                "pages": len(pages),
                "chunks": len(chunks),
                "size_bytes": len(raw_file.data),
            }

    return all_chunks, files_meta, warnings


def build_index_from_files(
    raw_files: list[RawDocumentFile],
    config: RAGConfig,
    embeddings: Embeddings | None = None,
    persist: bool = True,
) -> IngestionResult:
    """Build a fresh FAISS index from the given files (optionally persisting + manifest)."""
    embed_client = embeddings or get_embeddings(config)
    chunks, files_meta, warnings = split_raw_files(raw_files, config)

    if not chunks:
        return IngestionResult(
            vectorstore=None,
            manifest=_build_manifest(config, {}, 0),
            added_files=[],
            skipped_files=[],
            warnings=warnings or ["No readable content found in uploaded files."],
            rebuilt=True,
        )

    vectorstore = FAISS.from_documents(chunks, embed_client)
    manifest = _build_manifest(config, files_meta, len(chunks))

    if persist:
        root = Path(config.vectorstore_dir)
        root.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(root))
        _save_manifest(root, manifest)

    return IngestionResult(
        vectorstore=vectorstore,
        manifest=manifest,
        added_files=sorted(files_meta.keys()),
        skipped_files=[],
        warnings=warnings,
        rebuilt=True,
    )


def build_or_update_index(
    raw_files: list[RawDocumentFile],
    config: RAGConfig,
    embeddings: Embeddings | None = None,
    existing_vectorstore: FAISS | None = None,
    existing_manifest: dict[str, Any] | None = None,
    persist: bool = True,
) -> IngestionResult:
    """Incrementally add new files by SHA-256, or rebuild if config signature changed."""
    embed_client = embeddings or get_embeddings(config)

    if existing_vectorstore is None and persist and index_exists(config.vectorstore_dir):
        existing_manifest = existing_manifest or load_manifest(config.vectorstore_dir)
        if existing_manifest and _manifest_matches_config(existing_manifest, config):
            existing_vectorstore = load_vectorstore(config.vectorstore_dir, embed_client)

    can_increment = (
        existing_vectorstore is not None
        and existing_manifest is not None
        and _manifest_matches_config(existing_manifest, config)
    )

    if not can_increment:
        return build_index_from_files(raw_files, config, embed_client, persist=persist)

    assert existing_vectorstore is not None and existing_manifest is not None
    existing_files: dict[str, dict[str, Any]] = dict(existing_manifest.get("files", {}))
    existing_hashes = {meta["sha256"] for meta in existing_files.values() if "sha256" in meta}

    new_files: list[RawDocumentFile] = []
    skipped: list[str] = []
    for raw_file in raw_files:
        file_hash = sha256_bytes(raw_file.data)
        if file_hash in existing_hashes:
            skipped.append(sanitize_filename(raw_file.name))
        else:
            new_files.append(raw_file)

    if not new_files:
        return IngestionResult(
            vectorstore=existing_vectorstore,
            manifest=existing_manifest,
            added_files=[],
            skipped_files=skipped,
            warnings=[],
            rebuilt=False,
        )

    chunks, new_meta, warnings = split_raw_files(new_files, config)
    if not chunks:
        return IngestionResult(
            vectorstore=existing_vectorstore,
            manifest=existing_manifest,
            added_files=[],
            skipped_files=skipped,
            warnings=warnings,
            rebuilt=False,
        )

    new_vs = FAISS.from_documents(chunks, embed_client)
    existing_vectorstore.merge_from(new_vs)

    merged_files = {**existing_files, **new_meta}
    total_chunks = int(existing_vectorstore.index.ntotal)
    manifest = _build_manifest(config, merged_files, total_chunks)

    if persist:
        existing_vectorstore.save_local(str(config.vectorstore_dir))
        _save_manifest(config.vectorstore_dir, manifest)

    return IngestionResult(
        vectorstore=existing_vectorstore,
        manifest=manifest,
        added_files=sorted(new_meta.keys()),
        skipped_files=skipped,
        warnings=warnings,
        rebuilt=False,
    )


def remove_document_from_index(
    source_name: str,
    vectorstore: FAISS,
    manifest: dict[str, Any],
    config: RAGConfig,
    embeddings: Embeddings | None = None,
    persist: bool = True,
) -> tuple[FAISS | None, dict[str, Any] | None]:
    """Remove all chunks belonging to a single document without re-uploading others."""
    embed_client = embeddings or get_embeddings(config)
    ordered_docs, vectors = extract_docs_and_vectors(vectorstore)

    keep_docs: list[Document] = []
    keep_vectors: list[np.ndarray] = []
    for doc, vec in zip(ordered_docs, vectors, strict=True):
        if doc.metadata.get("source") != source_name:
            keep_docs.append(doc)
            keep_vectors.append(vec)

    if not keep_docs:
        if persist:
            from module.utilities import clear_folder

            clear_folder(config.vectorstore_dir)
        return None, None

    text_embeddings = [(d.page_content, v.tolist()) for d, v in zip(keep_docs, keep_vectors, strict=True)]
    metadatas = [dict(d.metadata) for d in keep_docs]
    new_vs = FAISS.from_embeddings(text_embeddings, embed_client, metadatas=metadatas)

    remaining_files = {
        name: meta for name, meta in manifest.get("files", {}).items() if name != source_name
    }
    new_manifest = _build_manifest(config, remaining_files, len(keep_docs))

    if persist:
        new_vs.save_local(str(config.vectorstore_dir))
        _save_manifest(config.vectorstore_dir, new_manifest)

    return new_vs, new_manifest


def extract_docs_and_vectors(vectorstore: FAISS) -> tuple[list[Document], np.ndarray]:
    """Extract ordered Documents and their stored FAISS vectors with zero re-embedding."""
    n = int(vectorstore.index.ntotal)
    if n == 0:
        return [], np.empty((0, 0), dtype=np.float32)

    docs: list[Document] = []
    vectors: list[np.ndarray] = []
    for idx in range(n):
        doc_id = vectorstore.index_to_docstore_id[idx]
        doc = vectorstore.docstore.search(doc_id)
        if isinstance(doc, Document):
            docs.append(doc)
            vectors.append(np.asarray(vectorstore.index.reconstruct(idx), dtype=np.float32))

    if not vectors:
        return [], np.empty((0, 0), dtype=np.float32)
    return docs, np.vstack(vectors)


def _manifest_matches_config(manifest: dict[str, Any], config: RAGConfig) -> bool:
    sig = config.index_signature()
    return all(manifest.get(key) == val for key, val in sig.items())
