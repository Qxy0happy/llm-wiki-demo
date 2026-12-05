from __future__ import annotations

import hashlib
from pathlib import Path

from wikimem.cache_manager import (
    DEFAULT_PROTOCOL_TEXT,
    L0_HEADER,
    L1_HEADER,
    ZERO_HOP_PROTOCOL_FIRST_PARAGRAPH,
    build_static_prefix,
    empty_cache_section,
)
from wikimem.config import ZERO_HOP_VERSION, load_config
from wikimem.tokenizer import estimate_tokens

EXPECTED_PROTOCOL = (
    "[0-hop 规则] 若下方 L1 常驻正文已完整、明确地回答了问题，必须直接作答，"
    "不得调用任何工具；回答末尾用 [[id]] 标注所依据的常驻页。"
    "仅当 L1 不足以回答时，才按工具协议检索。"
)


def test_protocol_first_paragraph_matches_spec_text() -> None:
    assert ZERO_HOP_PROTOCOL_FIRST_PARAGRAPH == EXPECTED_PROTOCOL
    assert DEFAULT_PROTOCOL_TEXT == EXPECTED_PROTOCOL + "\n\n"


def test_empty_prefix_is_deterministic_and_hashed(tmp_path: Path) -> None:
    config = load_config(tmp_path, mock=True, env={})
    first = build_static_prefix([], None, config)
    second = build_static_prefix([], None, config)

    assert first == second
    assert first.text.startswith(DEFAULT_PROTOCOL_TEXT)
    assert L0_HEADER in first.text
    assert L1_HEADER in first.text
    assert first.l0_ids == [] and first.l1_ids == []
    assert first.stale is False
    assert first.sha256 == hashlib.sha256(first.text.encode("utf-8")).hexdigest()
    assert first.bytes == len(first.text.encode("utf-8"))


def test_empty_prefix_token_accounting(tmp_path: Path) -> None:
    config = load_config(tmp_path, mock=True, env={})
    prefix = build_static_prefix([], None, config)

    assert prefix.l0_tokens_est == 7
    assert prefix.l1_tokens_est == 7
    assert prefix.protocol_tokens_est == estimate_tokens(DEFAULT_PROTOCOL_TEXT)
    assert prefix.protocol_tokens_est + prefix.l0_tokens_est + prefix.l1_tokens_est > 0


def test_protocol_override_is_normalized_to_blank_line(tmp_path: Path) -> None:
    config = load_config(tmp_path, mock=True, env={})
    prefix = build_static_prefix([], None, config, protocol="custom")
    assert prefix.text.startswith("custom\n\n" + L0_HEADER)


def test_empty_cache_section_shape(tmp_path: Path) -> None:
    config = load_config(tmp_path, mock=True, env={})
    prefix = build_static_prefix([], None, config)
    cache = empty_cache_section(prefix, config.cache)

    assert list(cache) == ["l0", "l1", "prefix", "stale", "zero_hop_version"]
    assert cache["l0"] == {
        "entries": 0,
        "ids": [],
        "tokens_est": 7,
        "budget_tokens": 4000,
        "utilization": 7 / 4000,
        "truncated": [],
    }
    assert cache["l1"]["pages"] == 0
    assert cache["l1"]["max_pages"] == 8
    assert cache["prefix"]["tokens_est"] == (
        prefix.protocol_tokens_est + prefix.l0_tokens_est + prefix.l1_tokens_est
    )
    assert cache["stale"] is False
    assert cache["zero_hop_version"] == ZERO_HOP_VERSION == "zhg1"
