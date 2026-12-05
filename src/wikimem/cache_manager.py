"""Static L0/L1 prompt prefix construction and the 0-hop protocol text.

The empty/no-pages path is complete here.  L0/L1 member selection for a
non-empty wiki is delivered by the status/cache change; this module keeps the
rendering skeleton (headers, protocol, token accounting, hashing) stable.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from .config import ZERO_HOP_VERSION, CacheConfig
from .errors import InternalError
from .models import Config, GraphMetrics, Page, StaticPrefix
from .tokenizer import estimate_tokens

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


def protocol_text(value: str | None = None) -> str:
    """Return the protocol text, normalized to end with exactly one blank line."""

    if value is None:
        return DEFAULT_PROTOCOL_TEXT
    if value.endswith("\n\n"):
        return value
    return value.rstrip("\n") + "\n\n"


def prefix_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_static_prefix(
    pages: Sequence[Page],
    metrics: GraphMetrics | None,
    config: Config,
    protocol: str | None = None,
) -> StaticPrefix:
    """Build the byte-stable static prefix.

    Only the empty-wiki case is implemented in the skeleton; selection of L0/L1
    members by global PageRank is owned by the cache/status change.
    """

    page_list = list(pages)
    if page_list:
        raise InternalError(
            "L0/L1 selection for a non-empty wiki is not implemented yet"
        )

    protocol_block = protocol_text(protocol)
    l0_block = L0_HEADER + "\n"
    l1_block = L1_HEADER + "\n"
    text = protocol_block + l0_block + "\n" + l1_block

    l0_tokens = estimate_tokens(L0_HEADER)
    l1_tokens = estimate_tokens(L1_HEADER)
    protocol_tokens = estimate_tokens(protocol_block)
    return StaticPrefix(
        text=text,
        l0_ids=[],
        l1_ids=[],
        l0_tokens_est=l0_tokens,
        l1_tokens_est=l1_tokens,
        protocol_tokens_est=protocol_tokens,
        sha256=prefix_sha256(text),
        bytes=len(text.encode("utf-8")),
        truncated_l0=[],
        skipped_l1=[],
        stale=False,
    )


def empty_cache_section(
    prefix: StaticPrefix, cache_config: CacheConfig
) -> dict[str, Any]:
    """The ``status.cache`` object for the empty prefix (shared shape for status)."""

    l0_budget = cache_config.l0_budget_tokens
    l1_budget = cache_config.l1_budget_tokens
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
            "pages": len(prefix.l1_ids),
            "tokens_est": prefix.l1_tokens_est,
            "budget_tokens": l1_budget,
            "utilization": (prefix.l1_tokens_est / l1_budget) if l1_budget > 0 else 0.0,
            "max_pages": cache_config.l1_max_pages,
            "skipped_over_budget": [],
            "skipped_empty_body": [],
            "skipped_bad_encoding": [],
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
