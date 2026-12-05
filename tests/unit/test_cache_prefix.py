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


# ---------------------------------------------------------------------------
# L0/L1 selection
# ---------------------------------------------------------------------------

from dataclasses import replace  # noqa: E402

import pytest  # noqa: E402

from wikimem.errors import ConfigError, StaleMetricsError  # noqa: E402
from wikimem.graph_engine import compute_content_digest  # noqa: E402
from wikimem.models import (  # noqa: E402
    ROLE_CORE,
    ROLE_MOC,
    GraphMetrics,
    Page,
    SourceRef,
)


def make_metrics(pages: list[Page], pagerank: dict[str, float]) -> GraphMetrics:
    return GraphMetrics(
        pagerank=pagerank,
        hits_hub={page.id: 0.0 for page in pages},
        hits_auth={page.id: 0.0 for page in pages},
        node_role={page.id: ROLE_CORE for page in pages},
        degrees={page.id: 0 for page in pages},
        in_degrees={page.id: 0 for page in pages},
        out_degrees={page.id: 0 for page in pages},
        content_digest=compute_content_digest(pages),
        pagerank_alpha=0.15,
    )


def cached_config(tmp_path: Path):
    return load_config(tmp_path, mock=True, env={})


def test_l0_entries_follow_pagerank_with_exact_rendering(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    pages = [
        Page(
            id="a",
            title="Alpha",
            summary="第一页",
            body="A body",
            sources=[SourceRef("raw/a.md", "0" * 64, "L1-L2")],
        ),
        Page(id="b", title="Beta", summary="", body="B body"),
    ]
    metrics = make_metrics(pages, {"a": 0.6, "b": 0.4})
    metrics = replace(
        metrics, node_role={"a": ROLE_CORE, "b": ROLE_MOC}
    )

    prefix = build_static_prefix(pages, metrics, config)

    assert prefix.l0_ids == ["a", "b"]
    assert "- [[a]] Alpha · 核心事实 — 第一页" in prefix.text
    assert "- [[b]] Beta · MOC/综述\n" in prefix.text
    assert prefix.text.index("- [[a]]") < prefix.text.index("- [[b]]")
    expected = estimate_tokens(L0_HEADER) + estimate_tokens(
        "- [[a]] Alpha · 核心事实 — 第一页\n"
    ) + estimate_tokens("- [[b]] Beta · MOC/综述\n")
    assert prefix.l0_tokens_est == expected


def test_l0_skips_entry_that_does_not_fit_and_keeps_trying(
    tmp_path: Path,
) -> None:
    config = cached_config(tmp_path)
    pages = [
        Page(id="a", title="Alpha", summary="", body="A"),
        Page(id="b", title="Beta", summary="", body="B"),
        Page(id="c", title="Gamma", summary="", body="C"),
    ]
    metrics = make_metrics(pages, {"a": 0.5, "b": 0.3, "c": 0.2})
    first_entry = "- [[a]] Alpha · 核心事实"
    budget = estimate_tokens(L0_HEADER) + estimate_tokens(first_entry + "\n")
    small = replace(config, cache=replace(config.cache, l0_budget_tokens=budget))

    prefix = build_static_prefix(pages, metrics, small)

    assert prefix.l0_ids == ["a"]
    assert prefix.truncated_l0 == ["b", "c"]


def test_l1_blocks_render_full_body_title_and_sources(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    pages = [
        Page(
            id="a",
            title="Alpha",
            summary="摘要不进 L1",
            body="# Alpha\n\nbody line\n",
            sources=[
                SourceRef("raw/a.md", "f" * 64, "L1-L3"),
                SourceRef("raw/b.md", "e" * 64, None),
            ],
        ),
        Page(id="b", title="Beta", summary="b", body="B body"),
    ]
    metrics = make_metrics(pages, {"a": 0.7, "b": 0.3})

    prefix = build_static_prefix(pages, metrics, config)

    assert prefix.l1_ids == ["a", "b"]
    assert "### [[a]] Alpha\n" in prefix.text
    assert "role: 核心事实 · sources: raw/a.md:L1-L3, raw/b.md\n" in prefix.text
    assert "# Alpha\n\nbody line" in prefix.text
    assert "f" * 64 not in prefix.text
    assert "摘要不进 L1" not in prefix.text.split("## 2. L1 常驻正文")[1].split(
        "### [[a]]"
    )[0]
    expected = estimate_tokens(L1_HEADER) + sum(
        estimate_tokens(
            f"### [[{page.id}]] {page.title}\n"
            f"role: 核心事实 · sources: "
            + (
                ", ".join(
                    source.path + (f":{source.lines}" if source.lines else "")
                    for source in page.sources
                )
                or "-"
            )
            + f"\n\n{page.body.strip(chr(10))}\n\n"
        )
        for page in pages
    )
    assert prefix.l1_tokens_est == expected


def test_l1_caps_page_count(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    pages = [Page(id=name, title=name, body=f"{name} body") for name in ("a", "b", "c")]
    metrics = make_metrics(pages, {"a": 0.5, "b": 0.3, "c": 0.2})
    capped = replace(config, cache=replace(config.cache, l1_max_pages=2))

    prefix = build_static_prefix(pages, metrics, capped)

    assert prefix.l1_ids == ["a", "b"]


def test_l1_skips_whole_over_budget_page_and_continues(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    big = Page(id="big", title="Big", body="大" * 5000)
    small = Page(id="small", title="Small", body="small body")
    metrics = make_metrics([big, small], {"big": 0.9, "small": 0.1})
    tight = replace(config, cache=replace(config.cache, l1_budget_tokens=1000))

    prefix = build_static_prefix([big, small], metrics, tight)

    assert prefix.l1_ids == ["small"]
    assert prefix.skipped_l1 == ["over_budget:big"]
    assert "大" * 10 not in prefix.text
    assert "small body" in prefix.text


def test_l1_skips_empty_body(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    empty = Page(id="empty", title="Empty", body="")
    solid = Page(id="solid", title="Solid", body="content")
    metrics = make_metrics([empty, solid], {"empty": 0.8, "solid": 0.2})

    prefix = build_static_prefix([empty, solid], metrics, config)

    assert prefix.l1_ids == ["solid"]
    assert prefix.skipped_l1 == ["empty_body:empty"]


def test_prefix_is_byte_stable_and_tracks_rendered_fields(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    page = Page(
        id="a",
        title="Alpha",
        summary="summary",
        body="body",
        sources=[SourceRef("raw/a.md", "0" * 64, "L1")],
        updated_at="2026-12-04",
    )
    metrics = make_metrics([page], {"a": 1.0})

    first = build_static_prefix([page], metrics, config)
    second = build_static_prefix([page], metrics, config)
    assert first == second

    renamed = replace(page, updated_at="2027-01-01")
    assert build_static_prefix([renamed], metrics, config).sha256 == first.sha256

    retitled = replace(page, title="Alpha 2")
    moved_metrics = make_metrics([retitled], {"a": 1.0})
    assert build_static_prefix([retitled], moved_metrics, config).sha256 != first.sha256

    resourced = replace(page, sources=[SourceRef("raw/b.md", "0" * 64, "L1")])
    moved_metrics = make_metrics([resourced], {"a": 1.0})
    assert build_static_prefix([resourced], moved_metrics, config).sha256 != first.sha256


def test_prefix_rejects_stale_or_missing_metrics(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    page = Page(id="a", title="A", body="body")

    with pytest.raises(StaleMetricsError):
        build_static_prefix([page], None, config)

    stale = replace(
        make_metrics([page], {"a": 1.0}), content_digest="0" * 64
    )
    with pytest.raises(StaleMetricsError):
        build_static_prefix([page], stale, config)

    wrong_alpha = replace(make_metrics([page], {"a": 1.0}), pagerank_alpha=0.2)
    with pytest.raises(StaleMetricsError):
        build_static_prefix([page], wrong_alpha, config)


def test_prefix_rejects_impossible_budget(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    page = Page(id="a", title="A", body="body")
    metrics = make_metrics([page], {"a": 1.0})
    tiny = replace(config, cache=replace(config.cache, l0_budget_tokens=1))

    with pytest.raises(ConfigError):
        build_static_prefix([page], metrics, tiny)
