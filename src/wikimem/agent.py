"""Query pipeline: zero-hop gate, cards, tools, answer, and trace.

The mock path is deterministic and never constructs an OpenAI client.  Real
mode computes the real gate and retrieval first, then either answers from the
L1 template (gate hit) or makes one chat call over the static prefix.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from .cache_manager import build_static_prefix, visible_texts
from .config import RAW_DIR, trace_path
from .errors import (
    DuplicateIdError,
    InputError,
    InternalError,
    StaleMetricsError,
    ToolError,
)
from .graph_engine import (
    personalized_pagerank,
    read_graph_metrics,
    scan_wiki,
)
from .models import (
    ROLE_CORE,
    compute_content_digest,
    ROLE_MOC,
    CandidateCard,
    Config,
    GraphMetrics,
    Page,
    PPRRankingEntry,
    PrefetchResult,
    QueryResult,
    RawSourceResult,
    ReadPage,
    ReadPagesResult,
    SeedRecallResult,
    StaticPrefix,
    TraceEvent,
    ZeroHopDecision,
)
from .retrieval import (
    EmbeddingTable,
    build_seed_recall,
    load_mock_embeddings,
    load_real_embeddings,
)
from .tokenizer import clip, norm, one_line, tokenize

_LOGGER = logging.getLogger("wikimem.agent")

_CORE_QUERY_LIMIT = 32768
_LLM_QUERY_LIMIT = 512
_ANSWER_FALLBACK = "未能在预算内完成检索，无法可靠回答该问题。"

_LINK_RE = re.compile(r"\[\[([^\[\]|\n#]*)(?:#[^\[\]\n]*)?(?:\|[^\[\]\n]*)?\]\]")
_CITATION_RE = re.compile(r"\[\[([^\[\]|#\n]+)")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]|\n")
_DIGIT_RE = re.compile(r"\d+")


# ---------------------------------------------------------------------------
# Candidate cards (section 6.2)
# ---------------------------------------------------------------------------


def _finite_score(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def build_cards(
    pages: Sequence[Page],
    metrics: GraphMetrics,
    ranking: Sequence[PPRRankingEntry],
    seed_ids: Sequence[str],
    *,
    limit: int = 15,
) -> list[CandidateCard]:
    """Build the eight-field cards, sorted by ``(-ppr_score, id)``."""

    seeds = set(seed_ids)
    scores = {entry.id: entry.ppr_score for entry in ranking}
    cards: list[CandidateCard] = []
    for page in pages:
        score = _finite_score(scores.get(page.id, 0.0))
        cards.append(
            CandidateCard(
                id=page.id,
                title=one_line(page.title),
                summary=one_line(page.summary),
                role=metrics.node_role.get(page.id, ROLE_CORE),
                ppr_score=score,
                is_seed=page.id in seeds,
                in_links_count=metrics.in_degrees.get(page.id, 0),
                out_links_count=metrics.out_degrees.get(page.id, 0),
            )
        )
    cards.sort(key=lambda card: (-card.ppr_score, card.id))
    return cards[:limit]


def render_cards(cards: Sequence[CandidateCard]) -> str:
    """The fixed three-line card rendering, one blank line between cards."""

    rendered: list[str] = []
    for rank, card in enumerate(cards, start=1):
        summary = card.summary or "（无摘要）"
        score = 0.0 if card.ppr_score == 0.0 else card.ppr_score
        rendered.append(
            f"[C{rank:02d}] id={card.id} ppr={score:.6f} "
            f"role={card.role} seed={1 if card.is_seed else 0} "
            f"in={card.in_links_count} out={card.out_links_count}\n"
            f"title: {card.title}\n"
            f"summary: {summary}"
        )
    return "\n\n".join(rendered)


# ---------------------------------------------------------------------------
# Prefetch (section 4 plus section 6.2)
# ---------------------------------------------------------------------------


def prefetch_candidates(
    query: str,
    *,
    pages: Sequence[Page],
    metrics: GraphMetrics,
    embeddings: EmbeddingTable,
    edges: Sequence[tuple[str, str]],
    config: Config,
    top_k: int | None = None,
    recall: SeedRecallResult | None = None,
    timings: dict[str, float] | None = None,
) -> PrefetchResult:
    """Core prefetch: seed recall, PPR, and cards (pure apart from logging)."""

    if len(query) > _CORE_QUERY_LIMIT:
        raise InputError(
            f"query exceeds {_CORE_QUERY_LIMIT} characters",
            code="query_too_long",
        )
    if recall is None:
        recall = build_seed_recall(pages, embeddings, query, config)
    seeds = {
        hit.node_id: hit.seed_weight
        for hit in recall.rrf[: config.retrieval.top_k_seeds]
    }
    ppr_started = time.perf_counter()
    ppr = personalized_pagerank(
        [page.id for page in pages],
        edges,
        seeds,
        alpha=config.ppr.alpha,
        beta=config.ppr.beta,
    )
    if timings is not None:
        timings["ppr"] = (time.perf_counter() - ppr_started) * 1000.0
    ranking = ppr.ranking
    if not ppr.converged:
        _LOGGER.warning("ppr did not converge after %d iterations", ppr.iterations)
    limit = config.retrieval.top_k_candidates if top_k is None else top_k
    seed_ids = [hit.node_id for hit in recall.rrf[: config.retrieval.top_k_seeds]]
    cards = build_cards(pages, metrics, ranking, seed_ids, limit=limit)
    return PrefetchResult(
        cards=cards,
        total_candidates=len(pages),
        card_truncated=len(pages) > limit,
        seed_recall=recall,
        ppr_ranking=ranking,
    )


# ---------------------------------------------------------------------------
# Mock listwise selector (section 6.4 / appendix D)
# ---------------------------------------------------------------------------


def mock_select(cards: Sequence[CandidateCard]) -> list[CandidateCard]:
    """Deterministic 3-5 page selection with seed/core/MOC quotas."""

    pool: list[CandidateCard] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()
    for card in cards:
        if card.ppr_score <= 0.0 or card.id in seen_ids:
            continue
        key = (one_line(card.title).casefold(), one_line(card.summary))
        if card.summary and key in seen_keys:
            continue
        seen_ids.add(card.id)
        if card.summary:
            seen_keys.add(key)
        pool.append(card)
    if len(pool) < 3:
        return pool

    target = min(4, len(pool))
    chosen: list[CandidateCard] = []

    def add(card: CandidateCard) -> None:
        if card not in chosen:
            chosen.append(card)

    for card in pool:
        if card.is_seed:
            add(card)
            break
    core_count = sum(1 for card in chosen if card.role == ROLE_CORE)
    for card in pool:
        if core_count >= 2:
            break
        if card.role == ROLE_CORE and card not in chosen:
            add(card)
            core_count += 1
    for card in pool:
        if card.role == ROLE_MOC and card.out_links_count >= 1 and card not in chosen:
            add(card)
            break
    for card in pool:
        if len(chosen) >= target:
            break
        add(card)
    return [card for card in pool if card in chosen]


# ---------------------------------------------------------------------------
# Read tools (section 6.1 / 6.3)
# ---------------------------------------------------------------------------


def _linked_targets(body: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in _LINK_RE.finditer(body)
        if match.group(1).strip()
    ]


def _normalize_raw(data: bytes) -> str:
    text = data.decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n")


_LINE_RE = re.compile(r"L(\d+)(?:-L(\d+))?")


class ToolHarness:
    """In-memory harness for the three read-only tools and their budgets."""

    def __init__(
        self,
        *,
        workspace: Path,
        config: Config,
        pages: Sequence[Page],
        metrics: GraphMetrics,
        cards: Sequence[CandidateCard],
        prefix: StaticPrefix,
        edges: Sequence[tuple[str, str]],
    ) -> None:
        self.workspace = Path(workspace)
        self.config = config
        self.page_by_id = {page.id: page for page in pages}
        self.metrics = metrics
        self.cards = list(cards)
        self.card_by_id = {card.id: card for card in cards}
        self.prefix = prefix
        self.edges = tuple(edges)
        self.prefetch_count = 0
        self.prefetch_result: PrefetchResult | None = None
        self.read_rounds = 0
        self.read_pages: list[ReadPage] = []
        self.read_page_map: dict[str, ReadPage] = {}
        self.read_entries: list[dict[str, Any]] = []
        self.tool_calls: dict[str, int] = {
            "total": 0,
            "prefetch_candidates": 0,
            "read_wiki_pages": 0,
            "read_raw_source": 0,
        }
        self.tool_attempts = 0

    # -- bookkeeping -------------------------------------------------------

    def _count(self, tool: str) -> None:
        self.tool_calls[tool] += 1
        self.tool_calls["total"] += 1
        self.tool_attempts += 1

    def _record(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        returned: Sequence[str] = (),
        missing: Sequence[str] = (),
        chars: int = 0,
        truncated: bool = False,
        ok: bool = True,
        error: dict[str, Any] | None = None,
        round_index: int | None = None,
    ) -> None:
        self.read_entries.append(
            {
                "round": self.read_rounds + 1 if round_index is None else round_index,
                "tool": tool,
                "args": args,
                "returned": list(returned),
                "missing": list(missing),
                "chars": chars,
                "truncated": truncated,
                "ok": ok,
                "error": error,
            }
        )

    # -- prefetch ----------------------------------------------------------

    def prefetch(
        self,
        query: str,
        top_k: int | None = None,
        result: PrefetchResult | None = None,
    ) -> PrefetchResult | ToolError:
        self._count("prefetch_candidates")
        if self.prefetch_count >= self.config.agent.max_prefetch_calls:
            return ToolError("prefetch_exhausted", "prefetch budget is exhausted")
        if not isinstance(query, str):
            return ToolError("invalid_arguments", "query must be a string")
        if len(query) > _LLM_QUERY_LIMIT:
            return ToolError(
                "query_too_long",
                f"query exceeds {_LLM_QUERY_LIMIT} characters for the tool wrapper",
            )
        if result is None:
            result = prefetch_candidates(
                pages=tuple(self.page_by_id.values()),
                metrics=self.metrics,
                edges=self.edges,
                embeddings=self._embeddings,
                query=query,
                config=self.config,
                top_k=top_k,
            )
        self.prefetch_count += 1
        self.prefetch_result = result
        return result

    # -- read_wiki_pages ---------------------------------------------------

    @property
    def _embeddings(self) -> EmbeddingTable:
        table = getattr(self, "embeddings", None)
        if table is None:
            raise InternalError("embedding table is not attached")
        return table

    def attach_embeddings(self, table: EmbeddingTable) -> None:
        self.embeddings = table

    def _positive_card_count(self) -> int:
        return sum(1 for card in self.cards if card.ppr_score > 0.0)

    def read_wiki_pages(self, doc_ids: Sequence[str]) -> ReadPagesResult | ToolError:
        self._count("read_wiki_pages")
        args = {
            "doc_ids": list(doc_ids) if isinstance(doc_ids, (list, tuple)) else doc_ids
        }
        if not isinstance(doc_ids, (list, tuple)) or not doc_ids:
            error = ToolError("invalid_arguments", "doc_ids must be a non-empty list")
            self._record(
                tool="read_wiki_pages", args=args, ok=False, error=error.to_dict()
            )
            return error
        if any(not isinstance(doc_id, str) or not doc_id for doc_id in doc_ids):
            error = ToolError("invalid_arguments", "doc_ids must contain strings")
            self._record(
                tool="read_wiki_pages", args=args, ok=False, error=error.to_dict()
            )
            return error
        if self.read_rounds >= self.config.agent.max_read_rounds:
            error = ToolError("read_rounds_exhausted", "read budget is exhausted")
            self._record(
                tool="read_wiki_pages", args=args, ok=False, error=error.to_dict()
            )
            return error

        unique: list[str] = []
        missing: list[str] = []
        seen: set[str] = set()
        for doc_id in doc_ids:
            if doc_id in seen:
                missing.append(doc_id)
                continue
            seen.add(doc_id)
            unique.append(doc_id)

        if self.read_rounds == 0:
            allowed = set(self.card_by_id)
        else:
            allowed = set(self.card_by_id)
            for read_page in self.read_pages:
                allowed.update(
                    target
                    for target in _linked_targets(read_page.body)
                    if target in self.page_by_id
                )

        new_ids: list[str] = []
        for doc_id in unique:
            if (
                doc_id in self.read_page_map
                or doc_id not in allowed
                or doc_id not in self.page_by_id
            ):
                missing.append(doc_id)
            else:
                new_ids.append(doc_id)
        if not new_ids:
            error = ToolError(
                "no_valid_ids",
                "none of the requested ids can be read",
                details={"missing": missing},
            )
            self._record(
                tool="read_wiki_pages",
                args=args,
                missing=missing,
                ok=False,
                error=error.to_dict(),
            )
            return error

        if self.read_rounds == 0:
            lower = min(self.config.agent.first_read_min, self._positive_card_count())
            upper = self.config.agent.first_read_max
            if len(new_ids) < lower or len(new_ids) > upper:
                error = ToolError(
                    "selection_size",
                    f"first read round must contain {lower}-{upper} new ids",
                    details={"count": len(new_ids), "min": lower, "max": upper},
                )
                self._record(
                    tool="read_wiki_pages",
                    args=args,
                    missing=missing,
                    ok=False,
                    error=error.to_dict(),
                )
                return error
        else:
            upper = self.config.agent.second_read_max
            if len(new_ids) > upper:
                error = ToolError(
                    "selection_size",
                    f"extra read round accepts at most {upper} new ids",
                    details={"count": len(new_ids), "max": upper},
                )
                self._record(
                    tool="read_wiki_pages",
                    args=args,
                    missing=missing,
                    ok=False,
                    error=error.to_dict(),
                )
                return error

        total_unique = len(self.read_page_map) + len(new_ids)
        if total_unique > 7:
            error = ToolError(
                "selection_size",
                "reading these ids would exceed the seven-page budget",
                details={"count": total_unique, "max": 7},
            )
            self._record(
                tool="read_wiki_pages",
                args=args,
                missing=missing,
                ok=False,
                error=error.to_dict(),
            )
            return error

        pages: list[ReadPage] = []
        for doc_id in new_ids:
            page = self.page_by_id[doc_id]
            read_page = ReadPage(
                id=page.id,
                title=page.title,
                body=page.body,
                sources=list(page.sources),
                chars=len(page.body),
            )
            self.read_page_map[doc_id] = read_page
            self.read_pages.append(read_page)
            pages.append(read_page)
        self.read_rounds += 1
        result = ReadPagesResult(
            pages=pages,
            missing=missing,
            chars=sum(page.chars for page in pages),
            truncated=False,
        )
        self._record(
            tool="read_wiki_pages",
            args=args,
            returned=[page.id for page in pages],
            missing=missing,
            chars=result.chars,
            round_index=self.read_rounds,
        )
        return result

    # -- read_raw_source ---------------------------------------------------

    def _read_error(
        self,
        code: str,
        message: str,
        args: dict[str, Any],
        **details: Any,
    ) -> ToolError:
        error = ToolError(code, message, details=details or None)
        self._record(tool="read_raw_source", args=args, ok=False, error=error.to_dict())
        return error

    def read_raw_source(
        self, source_path: str, lines: str | None = None
    ) -> RawSourceResult | ToolError:
        self._count("read_raw_source")
        args: dict[str, Any] = {"source_path": source_path, "lines": lines}
        if not self.read_page_map:
            return self._read_error("raw_before_pages", "read a wiki page first", args)
        if not isinstance(source_path, str) or not source_path:
            return self._read_error(
                "invalid_arguments", "source_path must be a string", args
            )
        if source_path.startswith("/") or "\\" in source_path:
            return self._read_error(
                "path_outside_raw",
                "source_path must be a relative path under raw/",
                args,
            )
        parts = PurePosixPath(source_path).parts
        if ".." in parts or not source_path.startswith(f"{RAW_DIR}/"):
            return self._read_error(
                "path_outside_raw",
                "source_path must be a relative path under raw/",
                args,
            )
        linked = {
            source.path for read_page in self.read_pages for source in read_page.sources
        }
        if source_path not in linked:
            return self._read_error(
                "source_not_linked", "source_path is not linked from a read page", args
            )
        raw_root = (self.workspace / RAW_DIR).resolve()
        resolved = (self.workspace / source_path).resolve()
        if raw_root != resolved and raw_root not in resolved.parents:
            return self._read_error(
                "path_outside_raw", "source_path resolves outside raw/", args
            )
        if not resolved.exists():
            return self._read_error("raw_not_found", "raw source does not exist", args)
        if not resolved.is_file():
            return self._read_error(
                "raw_not_file", "raw source is not a regular file", args
            )
        if resolved.suffix.lower() not in (".md", ".txt"):
            return self._read_error(
                "unsupported_raw_type", "only .md and .txt sources are readable", args
            )
        try:
            size = resolved.stat().st_size
        except OSError:
            return self._read_error("raw_not_found", "raw source is unreadable", args)
        if size > self.config.raw.max_bytes:
            return self._read_error(
                "raw_too_large",
                f"raw source exceeds {self.config.raw.max_bytes} bytes",
                args,
            )
        try:
            data = resolved.read_bytes()
        except OSError:
            return self._read_error("raw_not_found", "raw source is unreadable", args)
        try:
            text = _normalize_raw(data)
        except UnicodeDecodeError:
            return self._read_error(
                "invalid_encoding", "raw source is not valid UTF-8", args
            )
        if "\x00" in text:
            return self._read_error("not_text", "raw source contains NUL bytes", args)

        line_list = text.splitlines()
        line_count = len(line_list)
        selected_start = 1
        selected_end = line_count
        if lines is not None:
            match = (
                _LINE_RE.fullmatch(lines.strip()) if isinstance(lines, str) else None
            )
            if match is None:
                return self._read_error(
                    "invalid_line_range", "lines must look like L12 or L12-L40", args
                )
            selected_start = int(match.group(1))
            selected_end = (
                int(match.group(2)) if match.group(2) is not None else selected_start
            )
            if not (1 <= selected_start <= selected_end <= line_count):
                return self._read_error(
                    "invalid_line_range",
                    f"line range must satisfy 1 <= a <= b <= {line_count}",
                    args,
                )
        if lines is None:
            selected = text
        else:
            selected = "\n".join(line_list[selected_start - 1 : selected_end])
        truncated = False
        if len(selected) > self.config.raw.max_chars:
            selected = selected[: self.config.raw.max_chars]
            truncated = True
        result = RawSourceResult(
            path=source_path,
            text=selected,
            lines=lines,
            chars=len(selected),
            truncated=truncated,
        )
        self._record(
            tool="read_raw_source",
            args=args,
            returned=[source_path],
            chars=result.chars,
            truncated=truncated,
        )
        return result


# ---------------------------------------------------------------------------
# Mock extra read (section 6.4 R1/R2/R3)
# ---------------------------------------------------------------------------


def mock_extra_read(
    harness: ToolHarness,
    query: str,
) -> tuple[str, list[str] | str] | None:
    """Return ``("pages", ids)``/``("raw", path)`` for the first matching rule."""

    read_ids = [page.id for page in harness.read_pages]
    unread_cards = [card.id for card in harness.cards if card.id not in set(read_ids)]
    if len(read_ids) < 3:
        missing = max(0, min(3, 3 - len(read_ids)))
        chosen = unread_cards[: min(missing, harness.config.agent.second_read_max)]
        if chosen:
            return ("pages", chosen)
    keywords = ("前置", "依赖", "定义", "详见", "参见")
    for read_page in harness.read_pages:
        if not any(keyword in read_page.body for keyword in keywords):
            continue
        for target in _linked_targets(read_page.body):
            if target in harness.card_by_id and target not in set(read_ids):
                return ("pages", [target])
    match = _DIGIT_RE.search(query)
    if match is not None:
        digit = match.group(0)
        bodies = "\n".join(page.body for page in harness.read_pages)
        if digit not in bodies:
            for card in harness.cards:
                if card.id in set(read_ids):
                    continue
                if digit in card.summary:
                    return ("pages", [card.id])
            if harness.read_pages:
                first = harness.read_pages[0]
                if first.sources:
                    return ("raw", first.sources[0].path)
    return None


# ---------------------------------------------------------------------------
# Answer templates (section 6.5)
# ---------------------------------------------------------------------------


def best_sentences(body: str, q_tokens: Sequence[str], k: int) -> list[str]:
    """Pick ``k`` sentences by query-token overlap, then position."""

    query_set = set(q_tokens)
    pieces = [piece.strip() for piece in _SENTENCE_SPLIT_RE.split(norm(body))]
    scored: list[tuple[int, int, str]] = []
    for position, piece in enumerate(pieces):
        text = clip(one_line(piece), 120)
        if not text:
            continue
        overlap = len(set(tokenize(text)) & query_set)
        scored.append((-overlap, position, text))
    scored.sort()
    selected: list[str] = []
    seen: set[str] = set()
    for _, _, text in scored:
        if text in seen:
            continue
        seen.add(text)
        selected.append(text)
        if len(selected) >= k:
            break
    return selected


def render_mock_answer(query: str, read_pages: Sequence[Page]) -> str:
    """Template answer: intro, one bullet per read page, then sorted citations."""

    q_tokens = tokenize(query)
    read_ids = [page.id for page in read_pages]
    lines: list[str] = []
    if not read_pages:
        lines = [_ANSWER_FALLBACK, "", "## 引用", "（无）"]
        return "\n".join(lines)
    lines.append("以下根据已读取的 wiki 页面整理：")
    lines.append("")
    for page in read_pages:
        title = one_line(page.title) or page.id
        summary = one_line(page.summary)
        if not summary:
            summary = clip(one_line(page.body), 120)
        lines.append(f"- [[{page.id}]] {title}：{summary}")
        sentences = best_sentences(page.body, q_tokens, 1)
        lines.append(f"  关键：{sentences[0] if sentences else '（无）'}")
    lines.append("")
    lines.append("## 引用")
    for doc_id in sorted(set(read_ids)):
        lines.append(f"- [[{doc_id}]]")
    return "\n".join(lines)


def check_citations(
    answer: str, allowed: Sequence[str], known: Sequence[str] = ()
) -> dict[str, list[str]]:
    """Record cited/unread/unknown without rewriting the answer.

    ``unread`` are existing wiki ids outside the allowed set; ``unknown`` are
    citations that match no page at all.
    """

    allowed_set = set(allowed)
    known_set = set(known)
    cited = sorted({match.group(1).strip() for match in _CITATION_RE.finditer(answer)})
    cited = [doc_id for doc_id in cited if doc_id]
    outside = [doc_id for doc_id in cited if doc_id not in allowed_set]
    return {
        "cited": cited,
        "unread": [doc_id for doc_id in outside if doc_id in known_set],
        "unknown": [doc_id for doc_id in outside if doc_id not in known_set],
    }


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def zero_hop_gate(
    query: str,
    l1_ids: Sequence[str],
    pages: Sequence[Page],
    config: Config,
    *,
    l0_ids: Sequence[str] | None = None,
) -> ZeroHopDecision:
    """Deterministic 0-hop gate (section 5.6).

    ``Q`` is the distinct token sequence of the query; every L1 page is scored
    by how many of those tokens occur in its *visible* prefix text (rendered
    title, body, and the same page's L0 summary).  The decision is eligible
    only when the best score clears both configured thresholds and is strictly
    greater than the runner-up.
    """

    query_tokens = list(dict.fromkeys(tokenize(query)))
    n_query_tokens = len(query_tokens)
    query_set = set(query_tokens)
    page_by_id = {page.id: page for page in pages}
    l1_pages = [page_by_id[page_id] for page_id in l1_ids if page_id in page_by_id]
    if not l1_pages:
        return ZeroHopDecision(
            eligible=False,
            page_id=None,
            score=0,
            second_score=-1,
            cover=0.0,
            n_query_tokens=n_query_tokens,
            best=None,
        )

    l0_set = None if l0_ids is None else set(l0_ids)
    scores: dict[str, int] = {}
    for page in l1_pages:
        title, summary, body = visible_texts(page, config.cache)
        tokens = set(tokenize(title)) | set(tokenize(body))
        if l0_set is None or page.id in l0_set:
            tokens |= set(tokenize(summary))
        scores[page.id] = len(query_set & tokens)

    best = min(scores, key=lambda page_id: (-scores[page_id], page_id))
    best_score = scores[best]
    others = [score for page_id, score in scores.items() if page_id != best]
    second_score = max(others) if others else -1
    cover = (best_score / n_query_tokens) if n_query_tokens else 0.0
    min_cover_matches = math.ceil(
        config.cache.zero_hop_min_cover * n_query_tokens - 1e-9
    )
    eligible = (
        n_query_tokens > 0
        and best_score >= config.cache.zero_hop_min_matches
        and best_score >= min_cover_matches
        and best_score > second_score
    )
    return ZeroHopDecision(
        eligible=eligible,
        page_id=best if eligible else None,
        score=best_score,
        second_score=second_score,
        cover=cover,
        n_query_tokens=n_query_tokens,
        best=best,
    )


def render_zero_hop_answer(page: Page, query: str) -> str:
    """Direct answer from one L1 page (section 6.5)."""

    tokens = list(dict.fromkeys(tokenize(query)))
    title = one_line(page.title) or page.id
    summary = clip(one_line(page.summary), 160)
    sentences = best_sentences(page.body, tokens, 2)
    lines = [title, "", summary, ""]
    lines.extend(sentences)
    lines.append("## 引用")
    lines.append(f"- [[{page.id}]]")
    return "\n".join(lines)


def decision_hash(trace: TraceEvent) -> str:
    payload = json.dumps(
        trace.canonical_payload(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_trace(workspace: Path, config: Config, trace: TraceEvent) -> None:
    """Append one compact JSONL trace line; write failures only warn."""

    path = trace_path(workspace, config)
    line = json.dumps(
        trace.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
    except OSError:
        _LOGGER.warning("could not append the query trace")


# ---------------------------------------------------------------------------
# Metrics validation and the mock query loop
# ---------------------------------------------------------------------------


def _metrics_stale(metrics: GraphMetrics | None, pages: Sequence[Page]) -> bool:
    if metrics is None:
        return True
    ids = {page.id for page in pages}
    return (
        metrics.pagerank_alpha != 0.15
        or set(metrics.pagerank) != ids
        or set(metrics.node_role) != ids
        or set(metrics.in_degrees) != ids
        or set(metrics.out_degrees) != ids
    )


def _require_metrics(workspace: Path, pages: Sequence[Page]) -> GraphMetrics:
    metrics = read_graph_metrics(workspace)
    if _metrics_stale(metrics, pages):
        raise StaleMetricsError(
            "graph metrics are missing, damaged, or stale",
            hint="run 'wikimem index' to rebuild the caches",
        )
    assert metrics is not None
    if metrics.content_digest != compute_content_digest(pages):
        raise StaleMetricsError(
            "graph metrics do not match the current wiki content",
            hint="run 'wikimem index' to rebuild the caches",
        )
    return metrics


def _trace_cache(prefix: StaticPrefix, prompt_cache: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prefix_sha256": prefix.sha256,
        "prefix_bytes": prefix.bytes,
        "l0_ids": list(prefix.l0_ids),
        "l1_ids": list(prefix.l1_ids),
    }
    payload.update(prompt_cache)
    return payload


def run_query(
    *,
    workspace: Path,
    config: Config,
    query: str,
    top_n: int,
    strict: bool = False,
    no_trace: bool = False,
    adapter: Any | None = None,
) -> QueryResult:
    """Run ``wikimem query``; mock mode is fully client-free."""

    workspace = Path(workspace)
    if not config.mock and adapter is None:
        from .llm import create_adapter

        adapter = create_adapter(config)

    started = time.perf_counter()
    scan = scan_wiki(workspace)
    if scan.duplicate_ids:
        raise DuplicateIdError(
            "duplicate page id: " + ", ".join(scan.duplicate_ids),
            hint="give every page a unique id and filename stem",
        )
    pages = sorted(scan.pages, key=lambda page: page.id)
    metrics = _require_metrics(workspace, pages)
    if config.mock:
        embeddings = load_mock_embeddings(workspace, pages)
    else:
        embeddings = load_real_embeddings(workspace, pages, config)
    prefix = build_static_prefix(pages, metrics, config)

    tokens = list(dict.fromkeys(tokenize(query)))
    gate = zero_hop_gate(query, prefix.l1_ids, pages, config, l0_ids=prefix.l0_ids)
    cache = _trace_cache(
        prefix,
        {
            "mode": "mock",
            "explicit": False,
            "degraded": False,
            "hit": None,
            "skipped": None,
        },
    )

    if not config.mock:
        assert adapter is not None
        seed_started = time.perf_counter()
        recall = build_seed_recall(pages, embeddings, query, config)
        seed_ms = (time.perf_counter() - seed_started) * 1000.0

        card_limit = min(config.retrieval.top_k_candidates, 15)
        inner_timings: dict[str, float] = {}
        prefetch_started = time.perf_counter()
        prefetch_result = prefetch_candidates(
            pages=pages,
            metrics=metrics,
            edges=scan.edges,
            embeddings=embeddings,
            query=query,
            config=config,
            top_k=card_limit,
            recall=recall,
            timings=inner_timings,
        )
        prefetch_ms = (time.perf_counter() - prefetch_started) * 1000.0
        ppr_ms = inner_timings.get("ppr", 0.0)
        cards = prefetch_result.cards
        ids = [page.id for page in pages]
        prompt_cache = {
            "mode": config.llm.prompt_cache,
            "explicit": False,
            "degraded": False,
            "hit": None,
            "skipped": None,
        }

        if gate.eligible and gate.page_id is not None:
            page_by_id = {page.id: page for page in pages}
            page = page_by_id[gate.page_id]
            answer_started = time.perf_counter()
            answer = render_zero_hop_answer(page, query)
            citation = check_citations(answer, list(prefix.l1_ids), ids)
            answer_ms = (time.perf_counter() - answer_started) * 1000.0
        else:
            answer_started = time.perf_counter()
            chat = adapter.chat(
                [
                    {"role": "system", "content": prefix.text},
                    {"role": "user", "content": query},
                ],
                prefix_tokens_est=prefix.protocol_tokens_est
                + prefix.l0_tokens_est
                + prefix.l1_tokens_est,
            )
            answer = chat.text
            prompt_cache = chat.prompt_cache.to_dict()
            answer_ms = (time.perf_counter() - answer_started) * 1000.0
            citation = check_citations(answer, list(prefix.l1_ids), ids)

        tool_calls = {
            "total": 0,
            "prefetch_candidates": 0,
            "read_wiki_pages": 0,
            "read_raw_source": 0,
        }
        zero_hop = tool_calls["total"] == 0
        timings = {
            "prefetch": prefetch_ms,
            "seed_recall": seed_ms,
            "ppr": ppr_ms,
            "listwise": 0.0,
            "reads": 0.0,
            "answer": answer_ms,
            "total": (time.perf_counter() - started) * 1000.0,
        }
        trace = TraceEvent(
            schema="wikimem.query_trace",
            trace_version=1,
            mode="real",
            query=query,
            query_sha256=_sha256_text(query),
            tokens=tokens,
            n_tokens=len(tokens),
            zero_hop=zero_hop,
            hop=0 if zero_hop else 1,
            zero_hop_gate=gate,
            seed_recall=None if gate.eligible else recall,
            ppr_ranking=None if gate.eligible else prefetch_result.ppr_ranking,
            cards=[] if gate.eligible else cards,
            cache=_trace_cache(prefix, prompt_cache),
            card_total=0 if gate.eligible else len(pages),
            card_truncated=False if gate.eligible else len(pages) > card_limit,
            listwise=None,
            reads=[],
            tool_calls=tool_calls,
            tool_rounds=0,
            read_rounds=0,
            citation=citation,
            answer_sha256=_sha256_text(answer),
            answer_chars=len(answer),
            status="ok",
            forced_reason=None,
            error=None,
            timing_ms=timings,
            decision_sha256="",
        )
        trace = replace(trace, decision_sha256=decision_hash(trace))
        if not no_trace and config.trace.enabled:
            write_trace(workspace, config, trace)
        return QueryResult(answer=answer, trace=trace, status=trace.status)

    if gate.eligible and gate.page_id is not None:
        page_by_id = {page.id: page for page in pages}
        page = page_by_id[gate.page_id]
        answer_started = time.perf_counter()
        answer = render_zero_hop_answer(page, query)
        citation = check_citations(answer, prefix.l1_ids, list(page_by_id))
        answer_ms = (time.perf_counter() - answer_started) * 1000.0
        timings = {
            "prefetch": 0.0,
            "seed_recall": 0.0,
            "ppr": 0.0,
            "listwise": 0.0,
            "reads": 0.0,
            "answer": answer_ms,
            "total": (time.perf_counter() - started) * 1000.0,
        }
        trace = TraceEvent(
            schema="wikimem.query_trace",
            trace_version=1,
            mode="mock",
            query=query,
            query_sha256=_sha256_text(query),
            tokens=tokens,
            n_tokens=len(tokens),
            zero_hop=True,
            hop=0,
            zero_hop_gate=gate,
            seed_recall=None,
            ppr_ranking=None,
            cards=[],
            cache=cache,
            card_total=0,
            card_truncated=False,
            listwise=None,
            reads=[],
            tool_calls={
                "total": 0,
                "prefetch_candidates": 0,
                "read_wiki_pages": 0,
                "read_raw_source": 0,
            },
            tool_rounds=0,
            read_rounds=0,
            citation=citation,
            answer_sha256=_sha256_text(answer),
            answer_chars=len(answer),
            status="ok",
            forced_reason=None,
            error=None,
            timing_ms=timings,
            decision_sha256="",
        )
        trace = replace(trace, decision_sha256=decision_hash(trace))
        if not no_trace and config.trace.enabled:
            write_trace(workspace, config, trace)
        return QueryResult(answer=answer, trace=trace, status=trace.status)

    seed_started = time.perf_counter()
    recall = build_seed_recall(pages, embeddings, query, config)
    seed_ms = (time.perf_counter() - seed_started) * 1000.0

    card_limit = min(config.retrieval.top_k_candidates, 15)
    inner_timings: dict[str, float] = {}
    prefetch_started = time.perf_counter()
    prefetch_result = prefetch_candidates(
        pages=pages,
        metrics=metrics,
        edges=scan.edges,
        embeddings=embeddings,
        query=query,
        config=config,
        top_k=card_limit,
        recall=recall,
        timings=inner_timings,
    )
    prefetch_ms = (time.perf_counter() - prefetch_started) * 1000.0
    ppr_ms = inner_timings.get("ppr", 0.0)
    cards = prefetch_result.cards

    listwise_started = time.perf_counter()
    selected = mock_select(cards)
    listwise_ms = (time.perf_counter() - listwise_started) * 1000.0
    selected_ids = [card.id for card in selected]

    harness = ToolHarness(
        workspace=workspace,
        config=config,
        pages=pages,
        metrics=metrics,
        cards=cards,
        prefix=prefix,
        edges=scan.edges,
    )
    harness.attach_embeddings(embeddings)
    harness.prefetch(query, top_k=card_limit, result=prefetch_result)

    reads_started = time.perf_counter()
    if selected_ids:
        harness.read_wiki_pages(selected_ids)
    extra = mock_extra_read(harness, query)
    if extra is not None:
        kind, payload = extra
        if kind == "pages":
            harness.read_wiki_pages(list(payload))
        else:
            harness.read_raw_source(str(payload))
    reads_ms = (time.perf_counter() - reads_started) * 1000.0

    answer_started = time.perf_counter()
    read_page_models = [
        harness.page_by_id[read_page.id] for read_page in harness.read_pages
    ]
    answer = render_mock_answer(query, read_page_models)
    allowed = list(prefix.l1_ids) + [page.id for page in read_page_models]
    citation = check_citations(answer, allowed, [page.id for page in pages])
    answer_ms = (time.perf_counter() - answer_started) * 1000.0

    timings = {
        "prefetch": prefetch_ms,
        "seed_recall": seed_ms,
        "ppr": ppr_ms,
        "listwise": listwise_ms,
        "reads": reads_ms,
        "answer": answer_ms,
        "total": (time.perf_counter() - started) * 1000.0,
    }
    trace = TraceEvent(
        schema="wikimem.query_trace",
        trace_version=1,
        mode="mock",
        query=query,
        query_sha256=_sha256_text(query),
        tokens=tokens,
        n_tokens=len(tokens),
        zero_hop=False,
        hop=1,
        zero_hop_gate=gate,
        seed_recall=recall,
        ppr_ranking=prefetch_result.ppr_ranking,
        cards=cards,
        cache=cache,
        card_total=len(pages),
        card_truncated=len(pages) > card_limit,
        listwise={
            "selected": selected_ids,
            "source": "mock_select",
            "reason": "mock_rules",
            "invalid_attempts": 0,
            "forced": False,
            "forced_reason": None,
        },
        reads=harness.read_entries,
        tool_calls=dict(harness.tool_calls),
        tool_rounds=1 + harness.read_rounds,
        read_rounds=harness.read_rounds,
        citation=citation,
        answer_sha256=_sha256_text(answer),
        answer_chars=len(answer),
        status="ok",
        forced_reason=None,
        error=None,
        timing_ms=timings,
        decision_sha256="",
    )
    trace = replace(trace, decision_sha256=decision_hash(trace))
    if not no_trace and config.trace.enabled:
        write_trace(workspace, config, trace)
    return QueryResult(answer=answer, trace=trace, status=trace.status)
