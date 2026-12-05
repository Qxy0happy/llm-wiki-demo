"""BM25/vector/RRF retrieval and ``embeddings.npz`` handling."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .config import EMBEDDINGS_FILE, TOKENIZER_VERSION
from .errors import InternalError, StaleMetricsError
from .models import Config, Page, RouteHit, SeedHit, SeedRecallResult
from .tokenizer import norm, tokenize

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


def build_mock_embeddings(pages: Sequence[Page]) -> EmbeddingTable:
    """Build the deterministic mock table in memory without touching the cache."""

    return _table_from_payload(
        build_mock_payload(pages), rebuilt=True, reason="in_memory"
    )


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


# ---------------------------------------------------------------------------
# Read-only loading for ``query``
# ---------------------------------------------------------------------------


def load_mock_embeddings(workspace: Path, pages: Sequence[Page]) -> EmbeddingTable:
    """Load ``embeddings.npz`` for a query without ever rebuilding it.

    Missing, damaged, identity-mismatched, or digest-mismatched caches raise
    :class:`StaleMetricsError` so the CLI can exit 3 and point at ``index``.
    """

    path = Path(workspace) / EMBEDDINGS_FILE
    expected = build_mock_payload(pages)
    stored = _read_npz(path)
    if stored is None:
        reason = "missing" if not path.exists() else "damaged"
        raise StaleMetricsError(
            f"embeddings cache is {reason}",
            hint="run 'wikimem index' to rebuild the caches",
        )
    reason = _mismatch_reason(stored, expected)
    if reason is not None:
        raise StaleMetricsError(
            f"embeddings cache is {reason}",
            hint="run 'wikimem index' to rebuild the caches",
        )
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


# ---------------------------------------------------------------------------
# Real-mode embeddings (identity keyed by model/dim; rows reused by text hash)
# ---------------------------------------------------------------------------


def _ordered_embedding_inputs(
    pages: Sequence[Page],
) -> tuple[list[str], list[str], list[str]]:
    ordered = sorted(pages, key=lambda page: page.id)
    ids = [page.id for page in ordered]
    texts = [embed_text(page) for page in ordered]
    hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
    return ids, texts, hashes


def _real_content_hash(
    model: str, dim: int, ids: Sequence[str], hashes: Sequence[str]
) -> str:
    payload = {
        "format_version": EMBEDDINGS_FORMAT_VERSION,
        "mode": "openai",
        "model": model,
        "dim": int(dim),
        "ids": list(ids),
        "hashes": list(hashes),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _real_identity_reason(stored: dict[str, Any], model: str, dim: int) -> str | None:
    if (
        stored["format_version"] != EMBEDDINGS_FORMAT_VERSION
        or stored["mode"] != "openai"
        or stored["model"] != model
        or stored["dim"] != dim
        or stored["tokenizer_version"] != TOKENIZER_VERSION
        or stored["vocab"]
    ):
        return "incompatible"
    if stored["vectors"].shape[1:] != (dim,):
        return "corrupt"
    return None


def _write_real_npz(
    path: Path,
    *,
    model: str,
    dim: int,
    ids: Sequence[str],
    hashes: Sequence[str],
    vectors: np.ndarray,
    content_hash: str,
) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "wb") as handle:
            np.savez(
                handle,
                format_version=np.int64(EMBEDDINGS_FORMAT_VERSION),
                mode=np.array("openai"),
                model=np.array(model),
                dim=np.int64(dim),
                tokenizer_version=np.array(TOKENIZER_VERSION),
                ids=np.array(ids, dtype=str),
                hashes=np.array(hashes, dtype=str),
                vocab=np.array([], dtype=str),
                vectors=np.asarray(vectors, dtype=np.float64),
                content_hash=np.array(content_hash),
            )
        os.replace(temporary, path)
    except OSError:
        raise InternalError("cannot write embeddings", code="write_failed") from None


def ensure_real_embeddings(
    workspace: Path,
    pages: Sequence[Page],
    adapter: Any,
    config: Config,
) -> EmbeddingTable:
    """Reuse rows whose text hash is unchanged, embed the rest, write atomically."""

    path = Path(workspace) / EMBEDDINGS_FILE
    model = config.embedding.model
    dim = int(config.embedding.dim)
    ids, texts, hashes = _ordered_embedding_inputs(pages)

    stored = _read_npz(path)
    reason: str | None
    reusable: dict[str, np.ndarray] = {}
    if stored is None:
        reason = "missing" if not path.exists() else "corrupt"
    else:
        reason = _real_identity_reason(stored, model, dim)
        if reason is None and stored["vectors"].shape[0] != len(stored["ids"]):
            reason = "corrupt"
        if reason is None:
            reusable = {
                page_id: stored["vectors"][row]
                for row, page_id in enumerate(stored["ids"])
            }
            stored_hashes = dict(zip(stored["ids"], stored["hashes"]))
            if all(
                stored_hashes.get(page_id) == digest
                for page_id, digest in zip(ids, hashes)
            ):
                return EmbeddingTable(
                    mode="openai",
                    model=model,
                    dim=dim,
                    ids=ids,
                    hashes=hashes,
                    vocab=[],
                    vectors=stored["vectors"],
                    content_hash=stored["content_hash"],
                    rebuilt=False,
                    reason=None,
                )
            reason = "stale"

    stored_hashes = (
        dict(zip(stored["ids"], stored["hashes"]))
        if stored is not None and reusable
        else {}
    )
    needs_embedding = [
        (position, text)
        for position, (page_id, text, digest) in enumerate(zip(ids, texts, hashes))
        if stored_hashes.get(page_id) != digest
    ]
    vectors = np.zeros((len(ids), dim), dtype=np.float64)
    for position, page_id in enumerate(ids):
        if page_id in reusable:
            vectors[position] = reusable[page_id]
    if needs_embedding:
        embedded = adapter.embed([text for _position, text in needs_embedding])
        for row, (position, _text) in enumerate(needs_embedding):
            vectors[position] = embedded[row]

    content_hash = _real_content_hash(model, dim, ids, hashes)
    _write_real_npz(
        path,
        model=model,
        dim=dim,
        ids=ids,
        hashes=hashes,
        vectors=vectors,
        content_hash=content_hash,
    )
    return EmbeddingTable(
        mode="openai",
        model=model,
        dim=dim,
        ids=ids,
        hashes=hashes,
        vocab=[],
        vectors=vectors,
        content_hash=content_hash,
        rebuilt=True,
        reason=reason,
    )


def load_real_embeddings(
    workspace: Path, pages: Sequence[Page], config: Config
) -> EmbeddingTable:
    """Load a real-mode table for ``query``; mismatches raise ``stale_index``."""

    path = Path(workspace) / EMBEDDINGS_FILE
    model = config.embedding.model
    dim = int(config.embedding.dim)
    ids, _texts, hashes = _ordered_embedding_inputs(pages)
    stored = _read_npz(path)
    if stored is None:
        reason = "missing" if not path.exists() else "damaged"
        raise StaleMetricsError(
            f"embeddings cache is {reason}",
            hint="run 'wikimem index' to rebuild the caches",
        )
    reason = _real_identity_reason(stored, model, dim)
    if reason is None and stored["vectors"].shape[0] != len(stored["ids"]):
        reason = "damaged"
    if reason is None and (stored["ids"] != ids or stored["hashes"] != hashes):
        reason = "stale"
    if reason is not None:
        raise StaleMetricsError(
            f"embeddings cache is {reason}",
            hint="run 'wikimem index' to rebuild the caches",
        )
    return EmbeddingTable(
        mode="openai",
        model=model,
        dim=dim,
        ids=stored["ids"],
        hashes=stored["hashes"],
        vocab=[],
        vectors=stored["vectors"],
        content_hash=stored["content_hash"],
        rebuilt=False,
        reason=None,
    )


# ---------------------------------------------------------------------------
# BM25 route (section 4.2)
# ---------------------------------------------------------------------------

_FRONTMATTER_RE = re.compile(r"\A---[^\n]*\n.*?\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_WIKI_LINK_RE = re.compile(
    r"!?\[\[([^\[\]\|\n]*?)(?:#([^\[\]\|\n]*))?(?:\|([^\[\]\n]*))?\]\]"
)
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_HTML_TAG_RE = re.compile(r"<[^>]*>")


def _strip_frontmatter(text: str) -> str:
    if not text.startswith("---"):
        return text
    match = _FRONTMATTER_RE.match(text)
    return text[match.end() :] if match else text


def prepare_body(body: str) -> str:
    """BM25-only body preprocessing from section 4.2."""

    text = norm(body)

    def wiki(match: re.Match[str]) -> str:
        target = match.group(1).strip()
        anchor = (match.group(2) or "").strip()
        label = (match.group(3) or "").strip()
        if label:
            return f"{label} {target}"
        if anchor:
            return f"{target} {anchor}"
        return target

    text = _strip_frontmatter(text)
    text = _WIKI_LINK_RE.sub(wiki, text)
    text = _MD_IMAGE_RE.sub(lambda match: match.group(1), text)
    text = _MD_LINK_RE.sub(lambda match: match.group(1), text)
    return _HTML_TAG_RE.sub(" ", text)


def _bm25_corpus(page: Page, config: Config) -> list[str]:
    retrieval = config.retrieval
    return (
        tokenize(page.title) * retrieval.bm25_title_repeat
        + tokenize(page.summary) * retrieval.bm25_summary_repeat
        + tokenize(prepare_body(page.body)) * retrieval.bm25_body_repeat
    )


def bm25_ranking(
    pages: Sequence[Page], query: str, config: Config, *, top_n: int | None = None
) -> list[RouteHit]:
    """Positive BM25 hits sorted by ``(-score, id)`` and truncated to 20."""

    query_tokens = tokenize(query)
    ordered = sorted(pages, key=lambda page: page.id)
    if not ordered or not query_tokens:
        return []
    corpus = [_bm25_corpus(page, config) for page in ordered]
    if not any(corpus):
        return []
    retrieval = config.retrieval
    bm25 = BM25Okapi(
        corpus,
        k1=retrieval.bm25_k1,
        b=retrieval.bm25_b,
        epsilon=retrieval.bm25_epsilon,
    )
    scores = bm25.get_scores(query_tokens)
    ranked = [
        (page.id, float(score))
        for page, score in zip(ordered, scores)
        if float(score) > 0.0
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    limit = retrieval.bm25_top_n if top_n is None else top_n
    return [
        RouteHit(id=node, score=score, rank=position)
        for position, (node, score) in enumerate(ranked[:limit], start=1)
    ]


# ---------------------------------------------------------------------------
# Mock vector route (section 4.3) and RRF fusion (section 4.4)
# ---------------------------------------------------------------------------


def vector_ranking(
    table: EmbeddingTable, query: str, config: Config, *, top_n: int | None = None
) -> list[RouteHit]:
    """Positive mock-vector hits sorted by ``(-sim, id)`` and truncated to 20."""

    query_tokens = tokenize(query)
    if not query_tokens or table.vectors.size == 0 or not table.vocab:
        return []
    positions = {token: position for position, token in enumerate(table.vocab)}
    vector = np.zeros(len(table.vocab), dtype=np.float64)
    for token in query_tokens:
        position = positions.get(token)
        if position is not None:
            vector[position] += 1.0
    norm_value = math.sqrt(float(np.dot(vector, vector)))
    if norm_value == 0.0:
        return []
    vector = vector / norm_value
    similarities = (table.vectors * vector).sum(axis=1)
    ranked = [
        (node, float(similarity))
        for node, similarity in zip(table.ids, similarities)
        if float(similarity) > 0.0
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    limit = config.retrieval.vector_top_n if top_n is None else top_n
    return [
        RouteHit(id=node, score=score, rank=position)
        for position, (node, score) in enumerate(ranked[:limit], start=1)
    ]


def fuse_seeds(
    bm25_ranking: Sequence[RouteHit],
    vector_ranking: Sequence[RouteHit],
    *,
    rrf_k: int = 60,
    top_k_seeds: int = 5,
) -> list[SeedHit]:
    """Reciprocal-rank fusion over both routes (union, sorted by score)."""

    bm25_by_id = {hit.id: hit for hit in bm25_ranking}
    vector_by_id = {hit.id: hit for hit in vector_ranking}
    scores: dict[str, float] = {}
    for hit in bm25_ranking:
        scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (rrf_k + hit.rank)
    for hit in vector_ranking:
        scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (rrf_k + hit.rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    selected = [node for node, _ in ordered[:top_k_seeds]]
    total = sum(score for node, score in ordered if node in set(selected))
    hits: list[SeedHit] = []
    for node, score in ordered:
        bm25_hit = bm25_by_id.get(node)
        vector_hit = vector_by_id.get(node)
        hits.append(
            SeedHit(
                node_id=node,
                rrf_score=score,
                seed_weight=(score / total)
                if node in selected and total > 0.0
                else 0.0,
                bm25_rank=bm25_hit.rank if bm25_hit is not None else None,
                bm25_score=bm25_hit.score if bm25_hit is not None else None,
                vector_rank=vector_hit.rank if vector_hit is not None else None,
                vector_score=vector_hit.score if vector_hit is not None else None,
            )
        )
    return hits


def build_seed_recall(
    pages: Sequence[Page],
    table: EmbeddingTable,
    query: str,
    config: Config,
    *,
    top_k: int | None = None,
) -> SeedRecallResult:
    """Run both recall routes and fuse them into seeds."""

    retrieval = config.retrieval
    bm25_hits = bm25_ranking(pages, query, config)
    vector_hits = vector_ranking(table, query, config)
    rrf = fuse_seeds(
        bm25_hits,
        vector_hits,
        rrf_k=retrieval.rrf_k,
        top_k_seeds=retrieval.top_k_seeds if top_k is None else top_k,
    )
    empty_routes = [
        name
        for name, ranking in (("bm25", bm25_hits), ("vector", vector_hits))
        if not ranking
    ]
    fallback = "no_seeds" if not rrf else None
    return SeedRecallResult(
        bm25_ranking=bm25_hits,
        vector_ranking=vector_hits,
        rrf=rrf,
        rrf_k=retrieval.rrf_k,
        empty_routes=empty_routes,
        fallback=fallback,
    )
