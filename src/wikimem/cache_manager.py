"""Static L0/L1 prompt prefix construction and the 0-hop protocol text.

Selection is a pure function of ``(pages, metrics, config)``: L0/L1 members come
from the global PageRank order, the prefix is byte-stable, and no prefix file is
ever written.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from .config import ESTIMATOR_VERSION, ZERO_HOP_VERSION, CacheConfig
from .errors import ConfigError, StaleMetricsError
from .models import Config, GraphMetrics, Page, StaticPrefix, compute_content_digest
from .tokenizer import clip, estimate_tokens, norm, one_line

#: Exact first paragraph of the 0-hop protocol (spec section 5.6).
ZERO_HOP_PROTOCOL_FIRST_PARAGRAPH = (
    "[0-hop 规则] 若下方 L1 常驻正文已完整、明确地回答了问题，必须直接作答，"
    "不得调用任何工具；回答末尾用 [[id]] 标注所依据的常驻页。"
    "仅当 L1 不足以回答时，才按工具协议检索。"
)

#: Protocol text as embedded at the head of the static prefix (ends with a blank line).
DEFAULT_PROTOCOL_TEXT = ZERO_HOP_PROTOCOL_FIRST_PARAGRAPH + "\n\n"

L0_HEADER = "## 1. L0 全局索引"
L1_HEADER = "## 2. L1 常驻正文"

#: Human-facing 0-hop gate version; changes require re-running scenario 3.
ZERO_HOP_VERSION_NAME = ZERO_HOP_VERSION

L0_SKIPPED_REASONS = ("over_budget", "empty_body", "bad_encoding")


def protocol_text(value: str | None = None) -> str:
    """Return the protocol text, normalized to end with exactly one blank line."""

    if value is None:
        return DEFAULT_PROTOCOL_TEXT
    if value.endswith("\n\n"):
        return value
    return value.rstrip("\n") + "\n\n"


def prefix_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _render_title(page: Page, cache_config: CacheConfig) -> str:
    text = one_line(page.title) or page.id
    return clip(text, cache_config.l0_title_max_chars)


def _render_summary(page: Page, cache_config: CacheConfig) -> str:
    return clip(one_line(page.summary), cache_config.l0_summary_max_chars)


def _render_sources(page: Page) -> str:
    """Render ``path[:lines]`` anchors (SPEC section 5.4).

    ``sha256`` never enters the L1 text; ``lines`` is appended as
    ``path:L5-L7`` when the source is a fragment.
    """

    rendered = [
        f"{source.path}:{source.lines}" if source.lines else source.path
        for source in page.sources
    ]
    return ", ".join(rendered) if rendered else "-"


def render_l0_entry(page: Page, role: str, cache_config: CacheConfig) -> str:
    """One L0 line: ``- [[id]] title · role — summary`` (summary optional)."""

    entry = f"- [[{page.id}]] {_render_title(page, cache_config)} · {role}"
    summary = _render_summary(page, cache_config)
    if summary:
        entry += f" — {summary}"
    return entry


def _body_text(page: Page) -> str:
    return norm(page.body).strip("\n")


def render_l1_block(page: Page, role: str, cache_config: CacheConfig) -> str:
    """One full-page L1 block; the body is never truncated."""

    header = f"### [[{page.id}]] {_render_title(page, cache_config)}"
    meta = f"role: {role} · sources: {_render_sources(page)}"
    return f"{header}\n{meta}\n\n{_body_text(page)}"


def visible_texts(page: Page, cache_config: CacheConfig) -> tuple[str, str, str]:
    """The rendered title, summary, and body the 0-hop gate may inspect.

    Only these three fields are visible in the prefix: the L1 block shows the
    title and body, and the same page's L0 entry shows the title and summary.
    The page id, roles, sources, and frontmatter never count (section 5.6).
    """

    return (
        _render_title(page, cache_config),
        _render_summary(page, cache_config),
        _body_text(page),
    )


def _validate_metrics(pages: Sequence[Page], metrics: GraphMetrics | None) -> None:
    if not pages:
        return
    if metrics is None:
        raise StaleMetricsError(
            "graph metrics are missing",
            hint="run 'wikimem index' to rebuild the caches",
        )
    if metrics.pagerank_alpha != 0.15:
        raise StaleMetricsError(
            "graph metrics were built with a different PageRank alpha",
            hint="run 'wikimem index' to rebuild the caches",
        )
    if metrics.content_digest != compute_content_digest(pages):
        raise StaleMetricsError(
            "graph metrics do not match the current wiki content",
            hint="run 'wikimem index' to rebuild the caches",
        )
    for page in pages:
        if page.id not in metrics.pagerank or page.id not in metrics.node_role:
            raise StaleMetricsError(
                f"graph metrics are missing page {page.id!r}",
                hint="run 'wikimem index' to rebuild the caches",
            )
    ids = {page.id for page in pages}
    if set(metrics.pagerank) != ids or set(metrics.node_role) != ids:
        raise StaleMetricsError(
            "graph metrics do not cover exactly the current pages",
            hint="run 'wikimem index' to rebuild the caches",
        )


def _check_header_budget(header: str, budget: int, label: str) -> int:
    cost = estimate_tokens(header)
    if cost > budget:
        raise ConfigError(
            f"{label} budget {budget} cannot fit the section header cost {cost}",
            code="config_invalid",
        )
    return cost


def build_static_prefix(
    pages: Sequence[Page],
    metrics: GraphMetrics | None,
    config: Config,
    protocol: str | None = None,
) -> StaticPrefix:
    """Build the byte-stable static prefix (section 5.1-5.5)."""

    page_list = list(pages)
    _validate_metrics(page_list, metrics)
    cache_config = config.cache
    protocol_block = protocol_text(protocol)
    protocol_tokens = estimate_tokens(protocol_block)

    pagerank = metrics.pagerank if metrics is not None else {}
    roles = metrics.node_role if metrics is not None else {}
    order = sorted(page_list, key=lambda page: (-pagerank[page.id], page.id))

    l0_used = _check_header_budget(L0_HEADER, cache_config.l0_budget_tokens, "L0")
    l0_entries: list[str] = []
    l0_ids: list[str] = []
    truncated_l0: list[str] = []
    for page in order:
        entry = render_l0_entry(page, roles[page.id], cache_config)
        cost = estimate_tokens(entry + "\n")
        if l0_used + cost <= cache_config.l0_budget_tokens:
            l0_entries.append(entry)
            l0_ids.append(page.id)
            l0_used += cost
        else:
            truncated_l0.append(page.id)

    l1_used = _check_header_budget(L1_HEADER, cache_config.l1_budget_tokens, "L1")
    l1_blocks: list[str] = []
    l1_ids: list[str] = []
    skipped_l1: list[str] = []
    for page in order:
        if len(l1_ids) >= cache_config.l1_max_pages:
            break
        body = _body_text(page)
        if not body:
            skipped_l1.append(f"empty_body:{page.id}")
            continue
        block = render_l1_block(page, roles[page.id], cache_config)
        cost = estimate_tokens(block + "\n\n")
        if l1_used + cost > cache_config.l1_budget_tokens:
            skipped_l1.append(f"over_budget:{page.id}")
            continue
        l1_blocks.append(block)
        l1_ids.append(page.id)
        l1_used += cost

    l0_text = L0_HEADER + "\n" + "".join(entry + "\n" for entry in l0_entries)
    l1_text = L1_HEADER + "\n" + "".join(block + "\n\n" for block in l1_blocks)
    text = protocol_block + l0_text + "\n" + l1_text

    return StaticPrefix(
        text=text,
        l0_ids=l0_ids,
        l1_ids=l1_ids,
        l0_tokens_est=l0_used,
        l1_tokens_est=l1_used,
        protocol_tokens_est=protocol_tokens,
        sha256=prefix_sha256(text),
        bytes=len(text.encode("utf-8")),
        truncated_l0=truncated_l0,
        skipped_l1=skipped_l1,
        stale=False,
    )


def cache_section(prefix: StaticPrefix, cache_config: CacheConfig) -> dict[str, Any]:
    """The ``status.cache``/report cache object for a built prefix."""

    l0_budget = cache_config.l0_budget_tokens
    l1_budget = cache_config.l1_budget_tokens
    skipped: dict[str, list[str]] = {reason: [] for reason in L0_SKIPPED_REASONS}
    for entry in prefix.skipped_l1:
        reason, _, page_id = entry.partition(":")
        if reason in skipped and page_id:
            skipped[reason].append(page_id)
    return {
        "l0": {
            "entries": len(prefix.l0_ids),
            "ids": list(prefix.l0_ids),
            "tokens_est": prefix.l0_tokens_est,
            "budget_tokens": l0_budget,
            "utilization": (prefix.l0_tokens_est / l0_budget) if l0_budget > 0 else 0.0,
            "truncated": list(prefix.truncated_l0),
        },
        "l1": {
            "pages": list(prefix.l1_ids),
            "tokens_est": prefix.l1_tokens_est,
            "budget_tokens": l1_budget,
            "utilization": (prefix.l1_tokens_est / l1_budget) if l1_budget > 0 else 0.0,
            "max_pages": cache_config.l1_max_pages,
            "skipped_over_budget": skipped["over_budget"],
            "skipped_empty_body": skipped["empty_body"],
            "skipped_bad_encoding": skipped["bad_encoding"],
        },
        "prefix": {
            "sha256": prefix.sha256,
            "bytes": prefix.bytes,
            "tokens_est": prefix.protocol_tokens_est
            + prefix.l0_tokens_est
            + prefix.l1_tokens_est,
            "protocol_tokens_est": prefix.protocol_tokens_est,
        },
        "stale": prefix.stale,
        "zero_hop_version": ZERO_HOP_VERSION_NAME,
    }


def empty_cache_section(
    prefix: StaticPrefix, cache_config: CacheConfig
) -> dict[str, Any]:
    """Backwards-compatible name for :func:`cache_section`."""

    return cache_section(prefix, cache_config)


__all__ = [
    "DEFAULT_PROTOCOL_TEXT",
    "ESTIMATOR_VERSION",
    "L0_HEADER",
    "L1_HEADER",
    "ZERO_HOP_PROTOCOL_FIRST_PARAGRAPH",
    "build_static_prefix",
    "cache_section",
    "empty_cache_section",
    "prefix_sha256",
    "protocol_text",
    "render_l0_entry",
    "render_l1_block",
    "visible_texts",
]
