"""BM25/vector/RRF retrieval and ``embeddings.npz`` handling.

This change delivers the mock page-embedding cache; BM25, RRF, and the real
embedding adapter belong to later changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import EMBEDDINGS_FILE, TOKENIZER_VERSION
from .errors import InternalError
from .models import Page
from .tokenizer import tokenize

#: Fixed identity of the deterministic mock embedding model.
MOCK_MODEL = "mock-tf-v1"
EMBEDDINGS_FORMAT_VERSION = 1

_REQUIRED_KEYS = (
    "format_version",
    "mode",
    "model",
    "dim",
    "tokenizer_version",
    "ids",
    "hashes",
    "vocab",
    "vectors",
    "content_hash",
)


@dataclass(frozen=True)
class EmbeddingTable:
    """Loaded (or freshly built) page vectors plus their rebuild decision."""

    mode: str
    model: str
    dim: int
    ids: list[str] = field(default_factory=list)
    hashes: list[str] = field(default_factory=list)
    vocab: list[str] = field(default_factory=list)
    vectors: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.float64)
    )
    content_hash: str = ""
    rebuilt: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "model": self.model,
            "dim": self.dim,
            "rows": len(self.ids),
            "rebuilt": self.rebuilt,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class _Payload:
    ids: list[str]
    hashes: list[str]
    vocab: list[str]
    vectors: np.ndarray
    content_hash: str


def embed_text(page: Page) -> str:
    """Mock embedding input: ``title + "\\n" + summary`` (never trimmed)."""

    return f"{page.title}\n{page.summary}"


def _content_hash(
    ids: Sequence[str], hashes: Sequence[str], vocab: Sequence[str]
) -> str:
    payload = {
        "format_version": EMBEDDINGS_FORMAT_VERSION,
        "mode": "mock",
        "model": MOCK_MODEL,
        "dim": len(vocab),
        "tokenizer_version": TOKENIZER_VERSION,
        "ids": list(ids),
        "hashes": list(hashes),
        "vocab": list(vocab),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_mock_payload(pages: Sequence[Page]) -> _Payload:
    ordered = sorted(pages, key=lambda page: page.id)
    vocab_set: set[str] = set()
    texts = [embed_text(page) for page in ordered]
    for text in texts:
        vocab_set.update(tokenize(text))
    vocab = sorted(vocab_set)
    index = {token: position for position, token in enumerate(vocab)}
    vectors = np.zeros((len(ordered), len(vocab)), dtype=np.float64)
    for row, text in enumerate(texts):
        for token in tokenize(text):
            vectors[row, index[token]] += 1.0
        norm = math.sqrt(float(np.dot(vectors[row], vectors[row])))
        if norm > 0.0:
            vectors[row] /= norm
    ids = [page.id for page in ordered]
    hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
    return _Payload(
        ids=ids,
        hashes=hashes,
        vocab=vocab,
        vectors=vectors,
        content_hash=_content_hash(ids, hashes, vocab),
    )


def _table_from_payload(
    payload: _Payload, *, rebuilt: bool, reason: str | None
) -> EmbeddingTable:
    return EmbeddingTable(
        mode="mock",
        model=MOCK_MODEL,
        dim=len(payload.vocab),
        ids=list(payload.ids),
        hashes=list(payload.hashes),
        vocab=list(payload.vocab),
        vectors=payload.vectors,
        content_hash=payload.content_hash,
        rebuilt=rebuilt,
        reason=reason,
    )


def _as_list(value: Any) -> list[str]:
    array = np.asarray(value)
    if array.ndim == 0:
        return [str(array.item())]
    if array.ndim != 1:
        raise ValueError("expected a one-dimensional array")
    return [str(item) for item in array.tolist()]


def _read_npz(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in _REQUIRED_KEYS if key not in data]
            if missing:
                return None
            vectors = np.asarray(data["vectors"], dtype=np.float64)
            return {
                "format_version": int(np.asarray(data["format_version"]).item()),
                "mode": str(np.asarray(data["mode"]).item()),
                "model": str(np.asarray(data["model"]).item()),
                "dim": int(np.asarray(data["dim"]).item()),
                "tokenizer_version": str(np.asarray(data["tokenizer_version"]).item()),
                "ids": _as_list(data["ids"]),
                "hashes": _as_list(data["hashes"]),
                "vocab": _as_list(data["vocab"]),
                "vectors": vectors,
                "content_hash": str(np.asarray(data["content_hash"]).item()),
            }
    except Exception:  # noqa: BLE001 - a damaged cache must trigger a rebuild
        return None


def _mismatch_reason(stored: dict[str, Any], expected: _Payload) -> str | None:
    if (
        stored["format_version"] != EMBEDDINGS_FORMAT_VERSION
        or stored["mode"] != "mock"
        or stored["model"] != MOCK_MODEL
        or stored["tokenizer_version"] != TOKENIZER_VERSION
    ):
        return "incompatible"
    if stored["dim"] != len(expected.vocab):
        return "incompatible"
    if stored["vectors"].shape != (len(expected.ids), len(expected.vocab)):
        return "incompatible"
    if (
        stored["ids"] != expected.ids
        or stored["hashes"] != expected.hashes
        or stored["vocab"] != expected.vocab
    ):
        return "stale"
    if stored["content_hash"] != expected.content_hash:
        return "stale"
    return None


def _write_npz(path: Path, payload: _Payload) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "wb") as handle:
            np.savez(
                handle,
                format_version=np.int64(EMBEDDINGS_FORMAT_VERSION),
                mode=np.array("mock"),
                model=np.array(MOCK_MODEL),
                dim=np.int64(len(payload.vocab)),
                tokenizer_version=np.array(TOKENIZER_VERSION),
                ids=np.array(payload.ids, dtype=str),
                hashes=np.array(payload.hashes, dtype=str),
                vocab=np.array(payload.vocab, dtype=str),
                vectors=np.asarray(payload.vectors, dtype=np.float64),
                content_hash=np.array(payload.content_hash),
            )
        os.replace(temporary, path)
    except OSError:
        raise InternalError("cannot write embeddings", code="write_failed") from None


def ensure_mock_embeddings(workspace: Path, pages: Sequence[Page]) -> EmbeddingTable:
    """Reuse or atomically rebuild ``.wikimem/embeddings.npz``; never raise on corruption."""

    path = Path(workspace) / EMBEDDINGS_FILE
    expected = build_mock_payload(pages)
    stored = _read_npz(path)
    if stored is None:
        reason = "missing" if not path.exists() else "corrupt"
    else:
        reason = _mismatch_reason(stored, expected)
        if reason is None:
            return EmbeddingTable(
                mode="mock",
                model=MOCK_MODEL,
                dim=len(stored["vocab"]),
                ids=stored["ids"],
                hashes=stored["hashes"],
                vocab=stored["vocab"],
                vectors=stored["vectors"],
                content_hash=stored["content_hash"],
                rebuilt=False,
                reason=None,
            )
    _write_npz(path, expected)
    return _table_from_payload(expected, rebuilt=True, reason=reason)
