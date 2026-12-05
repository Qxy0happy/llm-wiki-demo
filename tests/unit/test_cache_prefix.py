from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wikimem.cache_manager import (
    DEFAULT_PROTOCOL_TEXT,
    L0_HEADER,
    L1_HEADER,
    ZERO_HOP_PROTOCOL_FIRST_PARAGRAPH,
    build_static_prefix,
    cache_section,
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
    assert cache["l1"]["pages"] == []
    assert cache["l1"]["max_pages"] == 8
    assert cache["prefix"]["tokens_est"] == (
        prefix.protocol_tokens_est + prefix.l0_tokens_est + prefix.l1_tokens_est
    )
    assert cache["stale"] is False
    assert cache["zero_hop_version"] == ZERO_HOP_VERSION == "zhg1"


# ---------------------------------------------------------------------------
# L0/L1 selection
# ---------------------------------------------------------------------------

from dataclasses import replace

import pytest

from support import demo

from wikimem.errors import ConfigError, StaleMetricsError
from wikimem.graph_engine import scan_wiki
from wikimem.models import (
    ROLE_CORE,
    ROLE_MOC,
    GraphMetrics,
    Page,
    SourceRef,
    compute_content_digest,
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
    metrics = replace(metrics, node_role={"a": ROLE_CORE, "b": ROLE_MOC})

    prefix = build_static_prefix(pages, metrics, config)

    assert prefix.l0_ids == ["a", "b"]
    assert "- [[a]] Alpha · 核心事实 — 第一页" in prefix.text
    assert "- [[b]] Beta · MOC/综述\n" in prefix.text
    assert prefix.text.index("- [[a]]") < prefix.text.index("- [[b]]")
    expected = (
        estimate_tokens(L0_HEADER)
        + estimate_tokens("- [[a]] Alpha · 核心事实 — 第一页\n")
        + estimate_tokens("- [[b]] Beta · MOC/综述\n")
    )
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
    assert (
        "摘要不进 L1"
        not in prefix.text.split("## 2. L1 常驻正文")[1].split("### [[a]]")[0]
    )
    expected = estimate_tokens(L1_HEADER) + sum(
        estimate_tokens(
            f"### [[{page.id}]] {page.title}\n"
            f"role: 核心事实 · sources: "
            + (
                ", ".join(
                    f"{source.path}:{source.lines}" if source.lines else source.path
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
    assert (
        build_static_prefix([resourced], moved_metrics, config).sha256 != first.sha256
    )


def test_prefix_rejects_stale_or_missing_metrics(tmp_path: Path) -> None:
    config = cached_config(tmp_path)
    page = Page(id="a", title="A", body="body")

    with pytest.raises(StaleMetricsError):
        build_static_prefix([page], None, config)

    stale = replace(make_metrics([page], {"a": 1.0}), content_digest="0" * 64)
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


# ---------------------------------------------------------------------------
# Calibration fixtures: APPENDIX C (9 pages) and the demo dataset (20 pages)
# ---------------------------------------------------------------------------


FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
GOLDENS = json.loads((FIXTURES / "pure_goldens.json").read_text("utf-8"))


APPENDIX_C_PAGES = {
    "cache": (
        "分层缓存",
        "L0 全局索引与 L1 常驻正文的缓存分层与 0-hop 命中策略。",
        "分层缓存如何配合 PPR 预取：L1 常驻正文直接回答高频问题，未命中时再由 PPR 预取候选卡片。",
    ),
    "bridge": (
        "软超图桥接",
        "多个种子共同指向的隐式机制页。",
        "桥接页不含查询关键词，只能由 PPR 捞起。",
    ),
    "bm25": (
        "BM25 检索",
        "基于词频的精确符号召回。",
        "BM25 负责专有名词与精确符号。",
    ),
    "guide": (
        "使用指南",
        "索引、查询、编译与巡检的操作入口。",
        "先运行索引，再执行查询；巡检在编译之后。",
    ),
    "arch": (
        "系统架构",
        "分层架构、模块边界与数据流。",
        "整体分为索引、检索、缓存与编译四个模块。",
    ),
    "ppr": (
        "PPR 图预取",
        "个性化 PageRank 的种子扩散与候选召回。",
        "PPR 在双向图上做带重启的随机游走。",
    ),
    "edge": (
        "边缘页",
        "低入度的长尾节点与预热脚本。",
        "边缘页依靠双路召回旁路进入候选。",
    ),
    "ingest": (
        "离线编译",
        "原始文档到 wiki 页面的增量编译。",
        "编译只更新受影响的综述页。",
    ),
    "lint": (
        "知识库巡检",
        "断链、孤立页与陈旧摘要的离线检查。",
        "巡检优先级由全局 PageRank 决定。",
    ),
}

APPENDIX_C_ROLES = {
    "cache": ROLE_CORE,
    "bridge": ROLE_CORE,
    "bm25": ROLE_MOC,
    "guide": ROLE_MOC,
    "arch": ROLE_MOC,
    "ppr": ROLE_MOC,
    "edge": ROLE_MOC,
    "ingest": ROLE_MOC,
    "lint": ROLE_MOC,
}

APPENDIX_C_PAGERANK = {
    "cache": 0.2753437428992269,
    "bridge": 0.13467378619934703,
    "bm25": 0.10829208346113707,
    "guide": 0.10522287589773187,
    "arch": 0.10400946825638131,
    "ppr": 0.1040094682563813,
    "edge": 0.07660469633036963,
    "ingest": 0.04592193934971232,
    "lint": 0.04592193934971232,
}


def appendix_c_case() -> tuple[list[Page], GraphMetrics]:
    pages = [
        Page(
            id=page_id,
            title=title,
            summary=summary,
            body=body,
            role=APPENDIX_C_ROLES[page_id],
        )
        for page_id, (title, summary, body) in APPENDIX_C_PAGES.items()
    ]
    metrics = make_metrics(pages, dict(APPENDIX_C_PAGERANK))
    metrics = replace(
        metrics,
        node_role=dict(APPENDIX_C_ROLES),
        hits_hub={page.id: 0.0 for page in pages},
        hits_auth={page.id: 0.0 for page in pages},
    )
    return pages, metrics


def demo_case(tmp_path: Path) -> tuple[list[Page], GraphMetrics]:
    """The real generated demo artifact (page bytes, link overlay, anchors).

    Metrics come from the calibration table because that table is authoritative
    for the 20-page topology; ``content_digest`` is recomputed from the actual
    generated pages.
    """

    demo.seed_workspace(tmp_path)
    pages = scan_wiki(tmp_path).pages
    raw = demo.load_calibration()
    metrics = GraphMetrics(
        pagerank={entry["id"]: entry["pagerank"] for entry in raw["pages"]},
        hits_hub={entry["id"]: entry["hits_hub"] for entry in raw["pages"]},
        hits_auth={entry["id"]: entry["hits_auth"] for entry in raw["pages"]},
        node_role={entry["id"]: entry["node_role"] for entry in raw["pages"]},
        degrees={entry["id"]: entry["degree"] for entry in raw["pages"]},
        in_degrees={entry["id"]: entry["in_degree"] for entry in raw["pages"]},
        out_degrees={entry["id"]: entry["out_degree"] for entry in raw["pages"]},
        content_digest=compute_content_digest(pages),
        pagerank_alpha=0.15,
    )
    return pages, metrics


def test_appendix_c_nine_page_prefix_tokens(tmp_path: Path) -> None:
    pages, metrics = appendix_c_case()
    prefix = build_static_prefix(pages, metrics, cached_config(tmp_path))

    assert prefix.l0_ids == GOLDENS["prefix_9"]["l0_ids"]
    assert prefix.l0_tokens_est == GOLDENS["prefix_9"]["l0_tokens_est"]
    assert prefix.l1_ids == GOLDENS["prefix_9"]["l1_ids"]
    assert prefix.l1_tokens_est == GOLDENS["prefix_9"]["l1_tokens_est"]
    assert prefix.truncated_l0 == []
    assert prefix.skipped_l1 == []


def test_demo_twenty_page_prefix_tokens_and_index(tmp_path: Path) -> None:
    pages, metrics = demo_case(tmp_path)
    config = cached_config(tmp_path)
    prefix = build_static_prefix(pages, metrics, config)

    # L1 renders ``path[:lines]`` (SPEC section 5.4) and the generated artifact
    # appends 22 topology-only links as HTML comments, so the generated
    # ``l1_tokens_est`` is 793.  DEMO-DATA's 737 was calibrated over path-only
    # anchors and comment-free calibration bodies.
    assert prefix.l0_tokens_est == 556
    assert prefix.l1_tokens_est == 793
    assert prefix.l0_ids == [
        "arch",
        "cache",
        "lint",
        "ingest",
        "moc",
        "guide",
        "bm25",
        "ppr",
        "bridge",
        "metrics",
        "vector",
        "agent",
        "schema",
        "eval",
        "rrf",
        "tokenizer",
        "raw",
        "hop",
        "cli",
        "edge",
    ]
    assert prefix.l1_ids == [
        "arch",
        "cache",
        "lint",
        "ingest",
        "moc",
        "guide",
        "bm25",
        "ppr",
    ]
    assert prefix.l1_ids.index("cache") == 1
    assert prefix.truncated_l0 == []
    assert prefix.skipped_l1 == []

    cache = cache_section(prefix, config.cache)
    assert cache["l1"]["pages"] == prefix.l1_ids
    assert cache["l1"]["pages"][1] == "cache"
    assert cache["l0"]["entries"] == 20
    assert cache["prefix"]["tokens_est"] == (prefix.protocol_tokens_est + 556 + 793)
    assert "raw/design.md:L5-L7" in prefix.text
    assert "sources: raw/cache.md\n" in prefix.text


def test_appendix_c_prefix_hash_and_bytes(tmp_path: Path) -> None:
    pages, metrics = appendix_c_case()
    config = cached_config(tmp_path)
    prefix = build_static_prefix(pages, metrics, config)

    assert prefix.sha256 == GOLDENS["prefix_9"]["sha256"]
    assert prefix.bytes == GOLDENS["prefix_9"]["bytes"]
    assert prefix.bytes == len(prefix.text.encode("utf-8"))
    assert prefix.sha256 == hashlib.sha256(prefix.text.encode("utf-8")).hexdigest()
    assert build_static_prefix(pages, metrics, config) == prefix


def test_demo_prefix_hash_and_bytes(tmp_path: Path) -> None:
    pages, metrics = demo_case(tmp_path)
    config = cached_config(tmp_path)
    prefix = build_static_prefix(pages, metrics, config)

    assert prefix.sha256 == (
        "8d6149dce1f67a1f911a79ad9f594582e55a669ffcb5d4f17b13b96189df752f"
    )
    assert prefix.bytes == 4676
    assert prefix.bytes == len(prefix.text.encode("utf-8"))
    assert build_static_prefix(pages, metrics, config).sha256 == prefix.sha256


def test_prefix_ignores_query_time_updated_at_and_workspace(tmp_path: Path) -> None:
    pages, metrics = demo_case(tmp_path)
    config = cached_config(tmp_path)
    first = build_static_prefix(pages, metrics, config)

    other_time = [replace(page, updated_at="2099-01-01T00:00:00Z") for page in pages]
    assert build_static_prefix(other_time, metrics, config).sha256 == first.sha256

    # Nothing in the prefix depends on a query, a clock, or the workspace path.
    other_config = replace(
        config, trace=replace(config.trace, path=".wikimem/traces/other.jsonl")
    )
    assert build_static_prefix(pages, metrics, other_config).sha256 == first.sha256


def test_prefix_changes_with_each_rendered_field(tmp_path: Path) -> None:
    pages, metrics = demo_case(tmp_path)
    config = cached_config(tmp_path)
    baseline = build_static_prefix(pages, metrics, config)
    by_id = {page.id: page for page in pages}

    def mutated(**changes: object) -> str:
        changed = replace(by_id["arch"], **changes)
        updated = [changed if page.id == "arch" else page for page in pages]
        moved = replace(
            metrics,
            content_digest=compute_content_digest(updated),
            pagerank={page.id: metrics.pagerank[page.id] for page in updated},
            node_role={page.id: metrics.node_role[page.id] for page in updated},
            hits_hub={page.id: metrics.hits_hub[page.id] for page in updated},
            hits_auth={page.id: metrics.hits_auth[page.id] for page in updated},
        )
        return build_static_prefix(updated, moved, config).sha256

    assert mutated(body=by_id["arch"].body + "\n新增正文") != baseline.sha256
    assert mutated(title="系统架构（改）") != baseline.sha256
    assert mutated(summary="改动后的摘要。") != baseline.sha256
    assert (
        mutated(sources=[SourceRef("raw/other.md", "0" * 64, "L9-L10")])
        != baseline.sha256
    )

    # L1 renders ``path[:lines]``, so editing only the anchor lines still
    # changes the prefix bytes.
    same_path = build_static_prefix(
        [
            replace(
                by_id["arch"], sources=[SourceRef("raw/design.md", "0" * 64, "L9-L10")]
            )
            if page.id == "arch"
            else page
            for page in pages
        ],
        metrics,
        config,
    )
    assert same_path.sha256 != baseline.sha256
