"""Graph scanning, edge construction, HITS/PageRank/PPR, and metric I/O.

Everything here is deterministic: pages and neighbours are ordered by ``id``,
edges are deduplicated and sorted, and every float is ``float64``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.sparse import csr_matrix

from .config import METRICS_FILE, SCHEMA_VERSION, WIKI_DIR
from .errors import InputError, InternalError
from .models import (
    DeadLink,
    compute_content_digest,
    GraphMetrics,
    Page,
    PPRRankingEntry,
    PPRResult,
    ROLE_CORE,
    ROLE_MOC,
    ScanResult,
    SkippedPage,
    SourceRef,
)

#: The single link grammar of section 2.2 (scan-once regex).
LINK_RE = re.compile(
    r"(?<!\\)\[\[([^\[\]\|\n]*?)(?:#([^\[\]\|\n]*))?(?:\|([^\[\]\n]*))?\]\]"
)

#: Inline code spans (any run length) are not scanned for links.
INLINE_CODE_RE = re.compile(r"(`+)(.*?)\1")

_INVALID_ID_CHARS = frozenset("#|[]\n\r")

HITS_TOL = 1e-8
HITS_MAX_ITERATIONS = 100
PAGERANK_ALPHA = 0.15
PAGERANK_TOL = 1e-8
PAGERANK_MAX_ITERATIONS = 200
PPR_ALPHA = 0.20
PPR_BETA = 1.0
PPR_TOL = 1e-6
PPR_MAX_ITERATIONS = 200
ROLE_EPSILON = 1e-9


# ---------------------------------------------------------------------------
# Page scanning
# ---------------------------------------------------------------------------


def alias_key(value: str) -> str:
    """``key(s) = casefold(NFKC(strip(s)))``; lookup only, ids stay verbatim."""

    return unicodedata.normalize("NFKC", value.strip()).casefold()


def is_valid_id(value: str) -> bool:
    """An id is trimmed non-empty and free of ``#|[]`` and newlines."""

    return (
        bool(value) and not (set(value) & _INVALID_ID_CHARS) and value == value.strip()
    )


def _string(value: Any) -> str:
    return "" if value is None else str(value)


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _aliases(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if item is not None)
    return (str(value),)


def _sources(value: Any) -> list[SourceRef]:
    if not isinstance(value, (list, tuple)):
        return []
    sources: list[SourceRef] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        path = item.get("path")
        if path is None:
            continue
        lines = item.get("lines")
        sources.append(
            SourceRef(
                path=str(path),
                sha256=_string(item.get("sha256")),
                lines=None if lines is None else str(lines),
            )
        )
    return sources


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str, int]:
    """Split ``text`` into frontmatter, body, and the body's line offset.

    The returned offset is the number of file lines that precede the first body
    line, so ``body line n`` sits at file line ``offset + n``.
    """

    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text, 0
    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            closing = index
            break
    if closing is None:
        raise ValueError("frontmatter is missing its closing fence")
    payload = yaml.safe_load("\n".join(lines[1:closing]))
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise ValueError("frontmatter is not a mapping")
    remaining = lines[closing + 1 :]
    offset = closing + 1
    if remaining and remaining[0] == "":
        remaining = remaining[1:]
        offset += 1
    return dict(payload), "\n".join(remaining), offset


def _strip_inline_code(line: str) -> str:
    return INLINE_CODE_RE.sub("", line)


def _iter_link_targets(body: str, offset: int) -> Iterable[tuple[str, int]]:
    """Yield ``(raw_target, file_line)`` for links outside code fences/spans."""

    fence_char: str | None = None
    fence_length = 0
    for number, line in enumerate(body.split("\n"), start=1):
        stripped = line.lstrip()
        if fence_char is not None:
            if stripped.startswith(fence_char * fence_length):
                fence_char = None
            continue
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence_char = stripped[0]
            fence_length = len(stripped) - len(stripped.lstrip(fence_char))
            continue
        for match in LINK_RE.finditer(_strip_inline_code(line)):
            yield match.group(1), offset + number


def _build_alias_table(
    pages: Sequence[Page],
) -> tuple[dict[str, str], list[str], list[str]]:
    """Return ``(table, duplicate_ids, alias_shadowed)`` per section 2.2."""

    ordered = sorted(pages, key=lambda page: page.id)
    table: dict[str, str] = {}
    duplicates: set[str] = set()
    for page in ordered:
        key = alias_key(page.id)
        existing = table.get(key)
        if existing is None:
            table[key] = page.id
        elif existing != page.id:
            duplicates.update((existing, page.id))

    shadowed: set[str] = set()
    for page in ordered:
        stem = Path(page.path).stem
        if stem == page.id:
            continue
        key = alias_key(stem)
        existing = table.get(key)
        if existing is None:
            table[key] = page.id
        elif existing != page.id:
            shadowed.add(key)

    for page in ordered:
        for alias in page.aliases:
            key = alias_key(alias)
            if not key:
                continue
            existing = table.get(key)
            if existing is None:
                table[key] = page.id
            elif existing != page.id:
                shadowed.add(key)

    return table, sorted(duplicates), sorted(shadowed)


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def compute_wiki_state_hash(raw_hashes: Mapping[str, str]) -> str:
    """``sha256`` over ``id \\t sha256(page_bytes) \\n``, id ascending."""

    digest = hashlib.sha256()
    for page_id in sorted(raw_hashes):
        digest.update(f"{page_id}\t{raw_hashes[page_id]}\n".encode("utf-8"))
    return digest.hexdigest()


def scan_wiki(workspace: Path) -> ScanResult:
    """Scan a single level of ``wiki/*.md`` and resolve its link graph."""

    wiki = Path(workspace) / WIKI_DIR
    if not wiki.is_dir():
        raise InputError(
            "workspace has no wiki/ directory",
            code="wiki_not_found",
            hint="create wiki/ and add Markdown pages",
        )

    entries = sorted(
        (
            entry
            for entry in wiki.iterdir()
            if entry.is_file()
            and entry.name.endswith(".md")
            and not entry.name.startswith(".")
            and not entry.name.endswith(".tmp")
        ),
        key=lambda path: path.name,
    )

    pages: list[Page] = []
    skipped: list[SkippedPage] = []
    raw_hashes: dict[str, str] = {}
    offsets: dict[str, int] = {}
    seen_ids: set[str] = set()

    for entry in entries:
        relative = f"{WIKI_DIR}/{entry.name}"
        try:
            raw = entry.read_bytes()
        except OSError as exc:
            skipped.append(
                SkippedPage(relative, "unreadable_page", str(exc).splitlines()[0])
            )
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            skipped.append(
                SkippedPage(relative, "invalid_encoding", "page is not valid UTF-8")
            )
            continue
        text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        try:
            meta, body, offset = _split_frontmatter(text)
        except (ValueError, yaml.YAMLError) as exc:
            skipped.append(
                SkippedPage(
                    relative,
                    "invalid_frontmatter",
                    " ".join(str(exc).split()) or "invalid frontmatter",
                )
            )
            continue

        meta_id = meta.get("id")
        if meta_id is None or (isinstance(meta_id, str) and not meta_id.strip()):
            page_id = entry.stem
        else:
            page_id = str(meta_id).strip()
        if not is_valid_id(page_id):
            skipped.append(
                SkippedPage(
                    relative,
                    "invalid_id",
                    f"page id {page_id!r} is invalid",
                )
            )
            continue

        page = Page(
            id=page_id,
            title=_string(meta.get("title")),
            summary=_string(meta.get("summary")),
            body=body,
            sources=_sources(meta.get("sources")),
            role=ROLE_CORE,
            path=relative,
            aliases=_aliases(meta.get("aliases")),
            updated_at=_optional_string(meta.get("updated_at")),
            generator=_optional_string(meta.get("generator")),
        )
        offsets[relative] = offset
        if page_id in seen_ids:
            pages.append(page)
            continue
        seen_ids.add(page_id)
        raw_hashes[page_id] = _hash_bytes(raw)
        pages.append(page)

    counts: dict[str, int] = {}
    for page in pages:
        counts[page.id] = counts.get(page.id, 0) + 1
    repeated = {page_id for page_id, count in counts.items() if count > 1}

    unique: list[Page] = []
    unique_ids: set[str] = set()
    for page in pages:
        if page.id in unique_ids:
            continue
        unique_ids.add(page.id)
        unique.append(page)
    unique.sort(key=lambda item: item.id)

    table, key_duplicates, shadowed = _build_alias_table(unique)
    duplicate_ids = sorted(repeated | set(key_duplicates))

    edges: set[tuple[str, str]] = set()
    dead: list[DeadLink] = []
    for page in unique:
        for target, line in _iter_link_targets(page.body, offsets.get(page.path, 0)):
            trimmed = target.strip()
            if not trimmed:
                continue
            resolved = table.get(alias_key(trimmed))
            if resolved is None:
                dead.append(DeadLink(page.id, target, line))
            elif resolved != page.id:
                edges.add((page.id, resolved))

    dead.sort(key=lambda link: (link.source_id, link.target, link.line))
    unique_hashes = {page.id: raw_hashes[page.id] for page in unique}
    return ScanResult(
        pages=unique,
        all_pages=sorted(pages, key=lambda page: (page.id, page.path)),
        dead_links=dead,
        skipped=skipped,
        duplicate_ids=duplicate_ids,
        wiki_state_hash=compute_wiki_state_hash(unique_hashes),
        content_digest=compute_content_digest(unique),
        edges=sorted(edges),
        alias_shadowed=shadowed,
    )


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Graph:
    """Index-numbered view of the directed and bidirectional graphs."""

    ids: tuple[str, ...]
    index: dict[str, int]
    edges: tuple[tuple[int, int], ...]
    out_neighbors: tuple[tuple[int, ...], ...]
    in_neighbors: tuple[tuple[int, ...], ...]
    bidir_neighbors: tuple[tuple[int, ...], ...]
    degrees: tuple[int, ...]


def build_graph(ids: Sequence[str], edges: Iterable[tuple[str, str]]) -> Graph:
    ordered = tuple(sorted(dict.fromkeys(ids)))
    index = {node: position for position, node in enumerate(ordered)}
    pairs = sorted(
        {
            (index[source], index[target])
            for source, target in edges
            if source in index and target in index and source != target
        }
    )
    out_sets = [set() for _ in ordered]
    in_sets = [set() for _ in ordered]
    bidir_sets = [set() for _ in ordered]
    for source, target in pairs:
        out_sets[source].add(target)
        in_sets[target].add(source)
        bidir_sets[source].add(target)
        bidir_sets[target].add(source)
    return Graph(
        ids=ordered,
        index=index,
        edges=tuple(pairs),
        out_neighbors=tuple(tuple(sorted(values)) for values in out_sets),
        in_neighbors=tuple(tuple(sorted(values)) for values in in_sets),
        bidir_neighbors=tuple(tuple(sorted(values)) for values in bidir_sets),
        degrees=tuple(len(values) for values in bidir_sets),
    )


def count_components(graph: Graph) -> int:
    seen: set[int] = set()
    components = 0
    for start in range(len(graph.ids)):
        if start in seen:
            continue
        components += 1
        stack = [start]
        seen.add(start)
        while stack:
            node = stack.pop()
            for neighbor in graph.bidir_neighbors[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
    return components


# ---------------------------------------------------------------------------
# HITS (directed) and roles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HitsResult:
    hub: dict[str, float]
    auth: dict[str, float]
    iterations: int
    converged: bool
    degenerate: bool


def compute_hits(graph: Graph) -> HitsResult:
    """HITS with ``h0 = 1/sqrt(n)``, alternating a/h, L2 normalization."""

    n = len(graph.ids)
    if n == 0:
        return HitsResult({}, {}, 0, True, True)

    adjacency = np.zeros((n, n), dtype=np.float64)
    for source, target in graph.edges:
        adjacency[source, target] = 1.0

    hub = np.full(n, 1.0 / math.sqrt(n), dtype=np.float64)
    auth = np.zeros(n, dtype=np.float64)
    iterations = 0
    converged = False
    degenerate = False

    for iterations in range(1, HITS_MAX_ITERATIONS + 1):
        auth = adjacency.T @ hub
        norm = math.sqrt(float(np.dot(auth, auth)))
        if norm == 0.0:
            auth = np.zeros(n, dtype=np.float64)
            hub = np.zeros(n, dtype=np.float64)
            degenerate = True
            break
        auth = auth / norm

        hub_next = adjacency @ auth
        norm = math.sqrt(float(np.dot(hub_next, hub_next)))
        if norm == 0.0:
            hub = np.zeros(n, dtype=np.float64)
            auth = np.zeros(n, dtype=np.float64)
            degenerate = True
            break
        hub_next = hub_next / norm

        done = float(np.abs(hub_next - hub).sum()) < HITS_TOL
        hub = hub_next
        if done:
            converged = True
            break

    return HitsResult(
        hub={node: float(hub[position]) for position, node in enumerate(graph.ids)},
        auth={node: float(auth[position]) for position, node in enumerate(graph.ids)},
        iterations=iterations,
        converged=converged,
        degenerate=degenerate,
    )


def node_roles(hits: HitsResult, ids: Iterable[str]) -> dict[str, str]:
    return {
        node: (
            ROLE_MOC
            if hits.hub.get(node, 0.0) - hits.auth.get(node, 0.0) > ROLE_EPSILON
            else ROLE_CORE
        )
        for node in ids
    }


# ---------------------------------------------------------------------------
# Global PageRank (alpha=0.15, beta=0) and personalized PageRank
# ---------------------------------------------------------------------------


def _transition_matrix(graph: Graph, beta: float) -> csr_matrix:
    """Row-normalized transition matrix as sorted CSR (float64).

    Only the edges are stored, so PPR/global PageRank stay sparse; neighbour
    order is the deterministic sorted order from :func:`build_graph`.
    """

    n = len(graph.ids)
    data: list[float] = []
    indices: list[int] = []
    indptr: list[int] = [0]
    if beta == 0.0:
        for node in range(n):
            neighbors = graph.bidir_neighbors[node]
            if neighbors:
                weight = 1.0 / len(neighbors)
                data.extend(weight for _ in neighbors)
                indices.extend(neighbors)
            indptr.append(len(data))
    else:
        inverse = np.maximum(np.asarray(graph.degrees, dtype=np.float64), 1.0) ** (
            -beta
        )
        for node in range(n):
            neighbors = graph.bidir_neighbors[node]
            if neighbors:
                weights = [float(inverse[neighbor]) for neighbor in neighbors]
                total = sum(weights)
                data.extend(weight / total for weight in weights)
                indices.extend(neighbors)
            indptr.append(len(data))
    matrix = csr_matrix(
        (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int32),
         np.asarray(indptr, dtype=np.int32)),
        shape=(n, n),
    )
    matrix.sort_indices()
    return matrix


def _dangling_indices(graph: Graph) -> np.ndarray:
    return np.asarray(
        [node for node in range(len(graph.ids)) if not graph.bidir_neighbors[node]],
        dtype=np.int64,
    )


def compute_global_pagerank(
    graph: Graph,
    *,
    alpha: float = PAGERANK_ALPHA,
    tol: float = PAGERANK_TOL,
    max_iterations: int = PAGERANK_MAX_ITERATIONS,
) -> tuple[dict[str, float], int, bool]:
    """Global PageRank with ``beta=0`` and ``p=1/n`` (section 3.5)."""

    n = len(graph.ids)
    if n == 0:
        return {}, 0, True
    transpose = _transition_matrix(graph, 0.0).T
    dangling = _dangling_indices(graph)
    p = np.full(n, 1.0 / n, dtype=np.float64)
    r = p.copy()
    iterations = 0
    converged = False
    for iterations in range(1, max_iterations + 1):
        dangling_mass = float(r[dangling].sum()) if dangling.size else 0.0
        r_next = alpha * p + (1.0 - alpha) * (transpose @ r + dangling_mass * p)
        done = float(np.abs(r_next - r).sum()) < tol
        r = r_next
        if done:
            converged = True
            break
    return (
        {node: float(r[position]) for position, node in enumerate(graph.ids)},
        iterations,
        converged,
    )


def personalized_pagerank(
    ids: Sequence[str],
    edges: Iterable[tuple[str, str]],
    seeds: Mapping[str, float] | None = None,
    *,
    alpha: float = PPR_ALPHA,
    beta: float = PPR_BETA,
    tol: float = PPR_TOL,
    max_iterations: int = PPR_MAX_ITERATIONS,
) -> PPRResult:
    """Personalized PageRank over the bidirectional graph (section 3.3)."""

    graph = build_graph(ids, edges)
    n = len(graph.ids)
    if n == 0:
        return PPRResult(scores={}, converged=True, iterations=0, ranking=[])

    p = np.zeros(n, dtype=np.float64)
    seed_ids: set[str] = set()
    for node, weight in (seeds or {}).items():
        position = graph.index.get(node)
        if position is None:
            continue
        value = float(weight)
        if value <= 0.0:
            continue
        p[position] += value
        seed_ids.add(node)
    total = float(p.sum())
    if total == 0.0:
        p = np.full(n, 1.0 / n, dtype=np.float64)
        seed_ids = set()
    else:
        p = p / total

    transpose = _transition_matrix(graph, beta).T
    dangling = _dangling_indices(graph)
    r = p.copy()
    iterations = 0
    converged = False
    for iterations in range(1, max_iterations + 1):
        dangling_mass = float(r[dangling].sum()) if dangling.size else 0.0
        r_next = alpha * p + (1.0 - alpha) * (transpose @ r + dangling_mass * p)
        done = float(np.abs(r_next - r).sum()) < tol
        r = r_next
        if done:
            converged = True
            break

    divisor = np.maximum(np.asarray(graph.degrees, dtype=np.float64), 1.0) ** (
        beta / 2.0
    )
    damped = r / divisor
    scores = {
        node: (0.0 if damped[position] == 0.0 else float(damped[position]))
        for position, node in enumerate(graph.ids)
    }
    ranking = [
        PPRRankingEntry(id=node, ppr_score=scores[node], is_seed=node in seed_ids)
        for node in sorted(graph.ids, key=lambda item: (-scores[item], item))
    ]
    return PPRResult(
        scores=scores,
        converged=converged,
        iterations=iterations,
        ranking=ranking,
    )


# ---------------------------------------------------------------------------
# Metric assembly and I/O
# ---------------------------------------------------------------------------


def compute_graph_metrics(
    pages: Sequence[Page],
    edges: Iterable[tuple[str, str]],
    *,
    wiki_state_hash: str,
    content_digest: str,
) -> tuple[GraphMetrics, Graph]:
    graph = build_graph(
        [page.id for page in sorted(pages, key=lambda item: item.id)], edges
    )
    hits = compute_hits(graph)
    pagerank, pagerank_iterations, pagerank_converged = compute_global_pagerank(graph)
    roles = node_roles(hits, graph.ids)
    metrics = GraphMetrics(
        pagerank=pagerank,
        hits_hub=hits.hub,
        hits_auth=hits.auth,
        node_role=roles,
        degrees={
            node: graph.degrees[position] for position, node in enumerate(graph.ids)
        },
        in_degrees={
            node: len(graph.in_neighbors[position])
            for position, node in enumerate(graph.ids)
        },
        out_degrees={
            node: len(graph.out_neighbors[position])
            for position, node in enumerate(graph.ids)
        },
        wiki_state_hash=wiki_state_hash,
        content_digest=content_digest,
        schema_version=SCHEMA_VERSION,
        pagerank_alpha=PAGERANK_ALPHA,
        pagerank_iterations=pagerank_iterations,
        pagerank_converged=pagerank_converged,
        hits_iterations=hits.iterations,
        hits_converged=hits.converged,
        hits_degenerate=hits.degenerate,
    )
    return metrics, graph


def metrics_json_bytes(metrics: GraphMetrics) -> bytes:
    payload = json.dumps(
        metrics.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return payload.encode("utf-8") + b"\n"


def write_graph_metrics(workspace: Path, metrics: GraphMetrics) -> Path:
    """Atomically write canonical ``.wikimem/graph_metrics.json``."""

    path = Path(workspace) / METRICS_FILE
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_bytes(metrics_json_bytes(metrics))
        os.replace(temporary, path)
    except OSError:
        raise InternalError("cannot write graph metrics", code="write_failed") from None
    return path


def _float_mapping(value: Any) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    mapping: dict[str, float] = {}
    for key, item in value.items():
        if not isinstance(key, str) or isinstance(item, bool):
            return None
        if not isinstance(item, (int, float)):
            return None
        mapping[key] = float(item)
    return mapping


def _int_mapping(value: Any) -> dict[str, int] | None:
    if value is None:
        return {}
    if not isinstance(value, dict):
        return None
    mapping: dict[str, int] = {}
    for key, item in value.items():
        if (
            not isinstance(key, str)
            or isinstance(item, bool)
            or not isinstance(item, int)
        ):
            return None
        mapping[key] = item
    return mapping


def _str_mapping(value: Any) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    mapping: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            return None
        mapping[key] = item
    return mapping


def _int_field(data: dict[str, Any], key: str) -> int | None:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _bool_field(data: dict[str, Any], key: str) -> bool | None:
    value = data.get(key)
    if not isinstance(value, bool):
        return None
    return value


def read_graph_metrics(workspace: Path) -> GraphMetrics | None:
    """Load ``graph_metrics.json``, returning ``None`` when missing or damaged.

    Alias keys (``global_pagerank``/``hub``/``authority``) are accepted on read
    exactly as the spec requires; the canonical names win when both exist.
    """

    path = Path(workspace) / METRICS_FILE
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != SCHEMA_VERSION:
        return None

    pagerank = _float_mapping(data.get("pagerank", data.get("global_pagerank")))
    hits_hub = _float_mapping(data.get("hits_hub", data.get("hub")))
    hits_auth = _float_mapping(data.get("hits_auth", data.get("authority")))
    node_role = _str_mapping(data.get("node_role"))
    degrees = _int_mapping(data.get("degrees"))
    in_degrees = _int_mapping(data.get("in_degrees"))
    out_degrees = _int_mapping(data.get("out_degrees"))
    alpha = data.get("pagerank_alpha")
    content_digest = data.get("content_digest")
    wiki_state_hash = data.get("wiki_state_hash", "")
    pagerank_iterations = _int_field(data, "pagerank_iterations")
    pagerank_converged = _bool_field(data, "pagerank_converged")
    hits_iterations = _int_field(data, "hits_iterations")
    hits_converged = _bool_field(data, "hits_converged")
    hits_degenerate = _bool_field(data, "hits_degenerate")
    if (
        pagerank is None
        or hits_hub is None
        or hits_auth is None
        or node_role is None
        or degrees is None
        or in_degrees is None
        or out_degrees is None
        or isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not isinstance(content_digest, str)
        or not isinstance(wiki_state_hash, str)
        or pagerank_iterations is None
        or pagerank_converged is None
        or hits_iterations is None
        or hits_converged is None
        or hits_degenerate is None
    ):
        return None
    return GraphMetrics(
        pagerank=pagerank,
        hits_hub=hits_hub,
        hits_auth=hits_auth,
        node_role=node_role,
        degrees=degrees,
        in_degrees=in_degrees,
        out_degrees=out_degrees,
        wiki_state_hash=wiki_state_hash,
        content_digest=content_digest,
        schema_version=SCHEMA_VERSION,
        pagerank_alpha=float(alpha),
        pagerank_iterations=pagerank_iterations,
        pagerank_converged=pagerank_converged,
        hits_iterations=hits_iterations,
        hits_converged=hits_converged,
        hits_degenerate=hits_degenerate,
    )
