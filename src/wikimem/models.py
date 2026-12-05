"""Public frozen value types shared by every WikiMem module.

This module has no intra-package imports: it only describes data.  JSON shapes
in ``to_dict`` follow the authoritative field lists in the build specification.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, TypeAlias

NodeID: TypeAlias = str

ROLE_MOC = "MOC/综述"
ROLE_CORE = "核心事实"


def _list_of_dicts(values: Any) -> list[dict[str, Any]]:
    return [value.to_dict() for value in values]


@dataclass(frozen=True)
class SourceRef:
    """One provenance anchor into ``raw/``."""

    path: str
    sha256: str
    lines: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "lines": self.lines}


@dataclass(frozen=True)
class SeedHit:
    """One candidate from the fused BM25/vector seed recall."""

    node_id: NodeID
    rrf_score: float
    seed_weight: float
    bm25_rank: int | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.node_id,
            "rrf_score": self.rrf_score,
            "seed_weight": self.seed_weight,
            "bm25_rank": self.bm25_rank,
            "bm25_score": self.bm25_score,
            "vector_rank": self.vector_rank,
            "vector_score": self.vector_score,
        }


@dataclass(frozen=True)
class RouteHit:
    """A positive-scoring hit from a single recall route."""

    id: NodeID
    score: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "score": self.score, "rank": self.rank}


@dataclass(frozen=True)
class SeedRecallResult:
    """Complete two-route seed recall output."""

    bm25_ranking: list[RouteHit] = field(default_factory=list)
    vector_ranking: list[RouteHit] = field(default_factory=list)
    rrf: list[SeedHit] = field(default_factory=list)
    rrf_k: int = 60
    empty_routes: list[str] = field(default_factory=list)
    fallback: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bm25_ranking": _list_of_dicts(self.bm25_ranking),
            "vector_ranking": _list_of_dicts(self.vector_ranking),
            "rrf": _list_of_dicts(self.rrf),
            "rrf_k": self.rrf_k,
            "empty_routes": list(self.empty_routes),
            "fallback": self.fallback,
        }


@dataclass(frozen=True)
class PPRRankingEntry:
    """One node's damped personalized-PageRank score."""

    id: NodeID
    ppr_score: float
    is_seed: bool

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "ppr_score": self.ppr_score, "is_seed": self.is_seed}


@dataclass(frozen=True)
class ZeroHopDecision:
    """Deterministic 0-hop gate decision, serialized as ``trace.zero_hop_gate``."""

    eligible: bool
    page_id: NodeID | None
    score: int
    second_score: int
    cover: float
    n_query_tokens: int
    best: NodeID | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "page_id": self.page_id,
            "score": self.score,
            "second_score": self.second_score,
            "cover": self.cover,
            "n_query_tokens": self.n_query_tokens,
            "best": self.best,
        }


@dataclass(frozen=True)
class CandidateCard:
    """The eight display fields of a prefetch candidate card."""

    id: NodeID
    title: str
    summary: str
    role: str
    ppr_score: float
    is_seed: bool
    in_links_count: int
    out_links_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "summary": self.summary,
            "role": self.role,
            "ppr_score": self.ppr_score,
            "is_seed": self.is_seed,
            "in_links_count": self.in_links_count,
            "out_links_count": self.out_links_count,
        }


@dataclass(frozen=True)
class GraphMetrics:
    """Graph metrics as stored in ``.wikimem/graph_metrics.json``.

    Disk keys are canonical (``pagerank``/``hits_hub``/``hits_auth``); the
    properties ``global_pagerank``/``hub``/``authority`` are read-only aliases
    used by the cache and status layers.
    """

    pagerank: dict[NodeID, float] = field(default_factory=dict)
    hits_hub: dict[NodeID, float] = field(default_factory=dict)
    hits_auth: dict[NodeID, float] = field(default_factory=dict)
    node_role: dict[NodeID, str] = field(default_factory=dict)
    degrees: dict[NodeID, int] = field(default_factory=dict)
    in_degrees: dict[NodeID, int] = field(default_factory=dict)
    out_degrees: dict[NodeID, int] = field(default_factory=dict)
    wiki_state_hash: str = ""
    content_digest: str = ""
    schema_version: int = 1
    pagerank_alpha: float = 0.15
    pagerank_iterations: int = 0
    pagerank_converged: bool = False
    hits_iterations: int = 0
    hits_converged: bool = False
    hits_degenerate: bool = False

    @property
    def global_pagerank(self) -> dict[NodeID, float]:
        return self.pagerank

    @property
    def hub(self) -> dict[NodeID, float]:
        return self.hits_hub

    @property
    def authority(self) -> dict[NodeID, float]:
        return self.hits_auth

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "wiki_state_hash": self.wiki_state_hash,
            "content_digest": self.content_digest,
            "pagerank": dict(self.pagerank),
            "pagerank_alpha": self.pagerank_alpha,
            "pagerank_iterations": self.pagerank_iterations,
            "pagerank_converged": self.pagerank_converged,
            "hits_hub": dict(self.hits_hub),
            "hits_auth": dict(self.hits_auth),
            "hits_iterations": self.hits_iterations,
            "hits_converged": self.hits_converged,
            "hits_degenerate": self.hits_degenerate,
            "node_role": dict(self.node_role),
            "degrees": dict(self.degrees),
            "in_degrees": dict(self.in_degrees),
            "out_degrees": dict(self.out_degrees),
        }


@dataclass(frozen=True)
class StaticPrefix:
    """A byte-stable system prefix made of protocol, L0, and L1 sections."""

    text: str
    l0_ids: list[NodeID] = field(default_factory=list)
    l1_ids: list[NodeID] = field(default_factory=list)
    l0_tokens_est: int = 0
    l1_tokens_est: int = 0
    protocol_tokens_est: int = 0
    sha256: str = ""
    bytes: int = 0
    truncated_l0: list[NodeID] = field(default_factory=list)
    skipped_l1: list[str] = field(default_factory=list)
    stale: bool = False


@dataclass(frozen=True)
class TraceEvent:
    """One ``query`` trace record.  ``timing_ms`` is excluded from the hash."""

    schema: str = "wikimem.query_trace"
    trace_version: int = 1
    mode: str = "mock"
    query: str = ""
    query_sha256: str = ""
    tokens: list[str] = field(default_factory=list)
    n_tokens: int = 0
    zero_hop: bool = False
    hop: int = 1
    zero_hop_gate: ZeroHopDecision | None = None
    seed_recall: SeedRecallResult | None = None
    ppr_ranking: list[PPRRankingEntry] | None = None
    cards: list[CandidateCard] = field(default_factory=list)
    cache: dict[str, Any] = field(default_factory=dict)
    card_total: int = 0
    card_truncated: bool = False
    listwise: dict[str, Any] | None = None
    reads: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: dict[str, int] = field(default_factory=dict)
    tool_rounds: int = 0
    read_rounds: int = 0
    citation: dict[str, list[str]] = field(default_factory=dict)
    answer_sha256: str = ""
    answer_chars: int = 0
    status: str = "ok"
    forced_reason: str | None = None
    error: dict[str, Any] | None = None
    timing_ms: dict[str, float] = field(default_factory=dict)
    decision_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "trace_version": self.trace_version,
            "mode": self.mode,
            "query": self.query,
            "query_sha256": self.query_sha256,
            "tokens": list(self.tokens),
            "n_tokens": self.n_tokens,
            "zero_hop": self.zero_hop,
            "hop": self.hop,
            "zero_hop_gate": None
            if self.zero_hop_gate is None
            else self.zero_hop_gate.to_dict(),
            "seed_recall": None
            if self.seed_recall is None
            else self.seed_recall.to_dict(),
            "ppr_ranking": (
                None
                if self.ppr_ranking is None
                else [entry.to_dict() for entry in self.ppr_ranking]
            ),
            "cards": [card.to_dict() for card in self.cards],
            "cache": dict(self.cache),
            "card_total": self.card_total,
            "card_truncated": self.card_truncated,
            "listwise": self.listwise,
            "reads": [dict(read) for read in self.reads],
            "tool_calls": dict(self.tool_calls),
            "tool_rounds": self.tool_rounds,
            "read_rounds": self.read_rounds,
            "citation": {key: list(value) for key, value in self.citation.items()},
            "answer_sha256": self.answer_sha256,
            "answer_chars": self.answer_chars,
            "status": self.status,
            "forced_reason": self.forced_reason,
            "error": self.error,
            "timing_ms": dict(self.timing_ms),
            "decision_sha256": self.decision_sha256,
        }

    def canonical_payload(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload.pop("timing_ms", None)
        payload.pop("decision_sha256", None)
        return payload


@dataclass(frozen=True)
class IngestReport:
    """``ingest --json`` report, keys per specification section 8.2."""

    schema_version: int = 1
    command: str = "ingest"
    status: str = "ok"
    raw_path: str = ""
    raw_sha256: str = ""
    wiki_state_before: str = ""
    wiki_state_after: str = ""
    created: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    moc_updated: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    removed_links: int = 0
    repaired_anchors: int = 0
    warnings: list[str] = field(default_factory=list)
    cache_status: str = "fresh"
    llm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "command": self.command,
            "status": self.status,
            "raw_path": self.raw_path,
            "raw_sha256": self.raw_sha256,
            "wiki_state_before": self.wiki_state_before,
            "wiki_state_after": self.wiki_state_after,
            "created": list(self.created),
            "updated": list(self.updated),
            "unchanged": list(self.unchanged),
            "moc_updated": list(self.moc_updated),
            "pending": list(self.pending),
            "removed_links": self.removed_links,
            "repaired_anchors": self.repaired_anchors,
            "warnings": list(self.warnings),
            "cache_status": self.cache_status,
            "llm_calls": self.llm_calls,
        }


@dataclass(frozen=True)
class LintFinding:
    """One deterministic (or semantic) lint finding."""

    code: str = ""
    severity: str = "info"
    message: str = ""
    page_id: NodeID | None = None
    file: str | None = None
    line: int | None = None
    pagerank: float | None = None
    rank: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "page_id": self.page_id,
            "file": self.file,
            "line": self.line,
            "pagerank": self.pagerank,
            "rank": self.rank,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class LintReport:
    """``lint --json`` report."""

    schema_version: int = 1
    command: str = "lint"
    workspace: str = ""
    wiki_state_hash: str = ""
    graph: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, int] = field(default_factory=dict)
    suppressed: dict[str, Any] = field(default_factory=dict)
    findings: list[LintFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["findings"] = [finding.to_dict() for finding in self.findings]
        return payload


@dataclass(frozen=True)
class Page:
    """A parsed wiki page as consumed by graph/retrieval/cache layers."""

    id: NodeID
    title: str = ""
    summary: str = ""
    body: str = ""
    sources: list[SourceRef] = field(default_factory=list)
    role: str = ROLE_CORE
    path: str = ""
    aliases: tuple[str, ...] = ()
    updated_at: str | None = None
    generator: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "summary": self.summary,
            "body": self.body,
            "sources": [source.to_dict() for source in self.sources],
            "role": self.role,
            "path": self.path,
            "aliases": list(self.aliases),
            "updated_at": self.updated_at,
            "generator": self.generator,
        }


def compute_content_digest(pages: Sequence[Page]) -> str:
    """``sha256`` over ``id, title, summary, body`` per page, id ascending.

    This lives in the leaf ``models`` module so ``cache_manager`` can validate
    metrics without importing ``graph_engine`` (SPEC section 11.1).
    """

    digest = hashlib.sha256()
    for page in sorted(pages, key=lambda item: item.id):
        digest.update(
            f"{page.id}\t{page.title}\t{page.summary}\t{page.body}\n".encode("utf-8")
        )
    return digest.hexdigest()


@dataclass(frozen=True)
class DeadLink:
    """A link target that resolves to no page."""

    source_id: NodeID
    target: str
    line: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "target": self.target, "line": self.line}


@dataclass(frozen=True)
class SkippedPage:
    """A page excluded from the graph with a reason."""

    path: str
    reason: str
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "reason": self.reason, "message": self.message}


@dataclass(frozen=True)
class ScanResult:
    """Deterministic result of scanning ``wiki/*.md``."""

    pages: list[Page] = field(default_factory=list)
    dead_links: list[DeadLink] = field(default_factory=list)
    skipped: list[SkippedPage] = field(default_factory=list)
    duplicate_ids: list[NodeID] = field(default_factory=list)
    wiki_state_hash: str = ""
    content_digest: str = ""
    edges: list[tuple[NodeID, NodeID]] = field(default_factory=list)
    alias_shadowed: list[str] = field(default_factory=list)
    all_pages: list[Page] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pages": [page.to_dict() for page in self.pages],
            "dead_links": [link.to_dict() for link in self.dead_links],
            "skipped": [page.to_dict() for page in self.skipped],
            "duplicate_ids": list(self.duplicate_ids),
            "wiki_state_hash": self.wiki_state_hash,
            "content_digest": self.content_digest,
            "edges": [[source, target] for source, target in self.edges],
            "alias_shadowed": list(self.alias_shadowed),
            "all_pages": [page.to_dict() for page in self.all_pages],
        }


@dataclass(frozen=True)
class PPRResult:
    """Personalized PageRank result over all nodes."""

    scores: dict[NodeID, float] = field(default_factory=dict)
    converged: bool = False
    iterations: int = 0
    ranking: list[PPRRankingEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scores": dict(self.scores),
            "converged": self.converged,
            "iterations": self.iterations,
            "ranking": [entry.to_dict() for entry in self.ranking],
        }


@dataclass(frozen=True)
class PrefetchResult:
    """Cards and supporting rankings returned by ``prefetch_candidates``."""

    cards: list[CandidateCard] = field(default_factory=list)
    total_candidates: int = 0
    card_truncated: bool = False
    seed_recall: SeedRecallResult | None = None
    ppr_ranking: list[PPRRankingEntry] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cards": [card.to_dict() for card in self.cards],
            "total_candidates": self.total_candidates,
            "card_truncated": self.card_truncated,
            "seed_recall": None
            if self.seed_recall is None
            else self.seed_recall.to_dict(),
            "ppr_ranking": (
                None
                if self.ppr_ranking is None
                else [entry.to_dict() for entry in self.ppr_ranking]
            ),
        }


@dataclass(frozen=True)
class ReadPage:
    """A page returned by ``read_wiki_pages``."""

    id: NodeID
    title: str = ""
    body: str = ""
    sources: list[SourceRef] = field(default_factory=list)
    chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "body": self.body,
            "sources": [source.to_dict() for source in self.sources],
            "chars": self.chars,
        }


@dataclass(frozen=True)
class ReadPagesResult:
    """Batch result of ``read_wiki_pages``."""

    pages: list[ReadPage] = field(default_factory=list)
    missing: list[NodeID] = field(default_factory=list)
    chars: int = 0
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "pages": [page.to_dict() for page in self.pages],
            "missing": list(self.missing),
            "chars": self.chars,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class RawSourceResult:
    """Result of ``read_raw_source``."""

    path: str
    text: str = ""
    lines: str | None = None
    chars: int = 0
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "text": self.text,
            "lines": self.lines,
            "chars": self.chars,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class QueryResult:
    """Answer plus trace returned by ``wikimem query``."""

    answer: str = ""
    trace: TraceEvent | None = None
    status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "trace": None if self.trace is None else self.trace.to_dict(),
        }


@dataclass(frozen=True)
class EmbeddingLoadResult:
    """Identity and rebuild decision for ``.wikimem/embeddings.npz``."""

    mode: str = "mock"
    model: str = "mock-tf-v1"
    dim: int = 0
    rows: int = 0
    rebuilt: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "model": self.model,
            "dim": self.dim,
            "rows": self.rows,
            "rebuilt": self.rebuilt,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class IndexReport:
    """``index --json`` report."""

    schema_version: int = 1
    command: str = "index"
    mock: bool = False
    status: str = "ok"
    workspace: str = ""
    wiki_state_hash: str = ""
    graph: dict[str, Any] = field(default_factory=dict)
    hits: dict[str, Any] = field(default_factory=dict)
    pagerank: dict[str, Any] = field(default_factory=dict)
    embeddings: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    skipped: list[SkippedPage] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "command": self.command,
            "mock": self.mock,
            "status": self.status,
            "workspace": self.workspace,
            "wiki_state_hash": self.wiki_state_hash,
            "graph": dict(self.graph),
            "hits": dict(self.hits),
            "pagerank": dict(self.pagerank),
            "embeddings": dict(self.embeddings),
            "cache": dict(self.cache),
            "warnings": list(self.warnings),
            "skipped": [page.to_dict() for page in self.skipped],
        }


# ---------------------------------------------------------------------------
# Configuration value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMConfig:
    mode: str = "real"
    prompt_cache: str = "auto"
    cache_min_prefix_tokens: int = 1024
    timeout_s: int = 60
    max_retries: int = 2


@dataclass(frozen=True)
class CacheConfig:
    l0_budget_tokens: int = 4000
    l1_budget_tokens: int = 12000
    l1_max_pages: int = 8
    l0_title_max_chars: int = 60
    l0_summary_max_chars: int = 100
    zero_hop_min_matches: int = 3
    zero_hop_min_cover: float = 0.6


@dataclass(frozen=True)
class RetrievalConfig:
    top_k_candidates: int = 15
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_epsilon: float = 0.25
    bm25_title_repeat: int = 3
    bm25_summary_repeat: int = 2
    bm25_body_repeat: int = 1
    bm25_top_n: int = 20
    vector_top_n: int = 20
    rrf_k: int = 60
    top_k_seeds: int = 5


@dataclass(frozen=True)
class AgentConfig:
    max_prefetch_calls: int = 1
    max_read_rounds: int = 2
    first_read_min: int = 3
    first_read_max: int = 5
    second_read_max: int = 2
    max_tool_attempts: int = 6
    deadline_s: int = 120
    final_grace_s: int = 30


@dataclass(frozen=True)
class ReadConfig:
    page_max_chars: int = 16000
    total_max_chars: int = 80000


@dataclass(frozen=True)
class RawConfig:
    max_bytes: int = 1048576
    max_chars: int = 20000


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str = "text-embedding-3-small"
    dim: int = 1536
    batch_size: int = 64
    timeout_s: int = 30
    max_retries: int = 2


@dataclass(frozen=True)
class PPRConfig:
    alpha: float = 0.20
    beta: float = 1.0


@dataclass(frozen=True)
class GraphConfig:
    pagerank_alpha: float = 0.15


@dataclass(frozen=True)
class IngestConfig:
    max_content_writes: int = 2
    max_new_pages: int = 1
    max_moc_writes: int = 2


@dataclass(frozen=True)
class LintConfig:
    top_n: int = 20


@dataclass(frozen=True)
class TraceConfig:
    enabled: bool = True
    path: str = ".wikimem/traces/query.jsonl"


@dataclass(frozen=True)
class Config:
    """Fully validated effective configuration.

    ``mock`` is the resolved runtime mode, not a YAML key.
    """

    llm: LLMConfig = field(default_factory=LLMConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    read: ReadConfig = field(default_factory=ReadConfig)
    raw: RawConfig = field(default_factory=RawConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    ppr: PPRConfig = field(default_factory=PPRConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    lint: LintConfig = field(default_factory=LintConfig)
    trace: TraceConfig = field(default_factory=TraceConfig)
    mock: bool = False
