"""Small shared helpers for hashing, filenames, timing, and Ollama health."""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from pathlib import Path
from typing import Any

import requests

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    basename = Path(filename).name
    cleaned = _SAFE_NAME_RE.sub("_", basename).strip("._")
    return cleaned or "document.txt"


def clear_folder(folder: str | Path) -> None:
    """Delete a folder and its contents if it exists."""
    target = Path(folder)
    if target.exists():
        shutil.rmtree(target)


class Timer:
    """Simple context manager measuring elapsed wall time in milliseconds."""

    def __init__(self) -> None:
        self._start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def check_ollama_status(base_url: str, required_models: list[str], timeout: float = 2.5) -> dict[str, Any]:
    """Check whether Ollama is reachable and which required models are pulled."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        return {
            "reachable": False,
            "installed_models": [],
            "missing_models": list(required_models),
            "error": str(exc),
        }

    installed = [m.get("name", "") for m in payload.get("models", [])]
    normalized = {name.split(":")[0] for name in installed}

    missing: list[str] = []
    for req in required_models:
        req_base = req.split(":")[0]
        if req not in installed and req_base not in normalized:
            missing.append(req)

    return {
        "reachable": True,
        "installed_models": installed,
        "missing_models": missing,
        "error": None,
    }
