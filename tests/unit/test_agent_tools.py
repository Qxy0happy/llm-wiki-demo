from __future__ import annotations

from pathlib import Path

from wikimem.agent import (
    ToolHarness,
    build_cards,
    mock_extra_read,
)
from wikimem.config import load_config
from wikimem.models import (
    ROLE_CORE,
    GraphMetrics,
    Page,
    PPRRankingEntry,
    SourceRef,
    StaticPrefix,
)
from wikimem.retrieval import EmbeddingTable

HASH = "0" * 64


def config():
    return load_config(Path("."), mock=True, env={})


def page(node: str, body: str = "", sources: list[SourceRef] | None = None) -> Page:
    return Page(
        id=node,
        title=f"标题 {node}",
        summary=f"摘要 {node}",
        body=body or f"{node} 正文",
        sources=sources or [],
    )


def make_harness(
    tmp_path: Path,
    pages: list[Page],
    *,
    ppr_scores: dict[str, float] | None = None,
) -> ToolHarness:
    scores = ppr_scores or {item.id: 0.1 for item in pages}
    ranking = [
        PPRRankingEntry(id=item.id, ppr_score=scores.get(item.id, 0.0), is_seed=False)
        for item in pages
    ]
    metrics = GraphMetrics(
        pagerank={item.id: 0.1 for item in pages},
        node_role={item.id: ROLE_CORE for item in pages},
        in_degrees={item.id: 0 for item in pages},
        out_degrees={item.id: 1 for item in pages},
    )
    cards = build_cards(pages, metrics, ranking, [], limit=15)
    harness = ToolHarness(
        workspace=tmp_path,
        config=config(),
        pages=pages,
        metrics=metrics,
        cards=cards,
        prefix=StaticPrefix(text=""),
        edges=[],
    )
    harness.attach_embeddings(EmbeddingTable(mode="mock", model="mock-tf-v1", dim=0))
    return harness


def test_first_read_round_requires_three_to_five_card_ids(tmp_path: Path) -> None:
    harness = make_harness(tmp_path, [page("a"), page("b"), page("c")])

    result = harness.read_wiki_pages(["a", "b"])
    assert result.code == "selection_size"
    assert harness.read_rounds == 0

    result = harness.read_wiki_pages(["a", "b", "c"])
    assert [item.id for item in result.pages] == ["a", "b", "c"]
    assert harness.read_rounds == 1


def test_first_read_round_reports_ids_outside_cards_as_missing(tmp_path: Path) -> None:
    harness = make_harness(tmp_path, [page("a"), page("b"), page("c"), page("d")])

    result = harness.read_wiki_pages(["a", "b", "c", "ghost"])

    assert [item.id for item in result.pages] == ["a", "b", "c"]
    assert result.missing == ["ghost"]
    assert harness.read_rounds == 1

    other = make_harness(tmp_path / "other", [page("a"), page("b"), page("c")])
    assert other.read_wiki_pages(["ghost"]).code == "no_valid_ids"


def test_missing_and_repeated_ids_are_reported_without_charging(tmp_path: Path) -> None:
    harness = make_harness(tmp_path, [page("a"), page("b"), page("c"), page("d")])
    harness.read_wiki_pages(["a", "b", "c"])

    result = harness.read_wiki_pages(["a", "b", "c"])

    assert result.code == "no_valid_ids"
    assert result.details["missing"] == ["a", "b", "c"]


def test_extra_round_accepts_links_from_first_round_bodies(tmp_path: Path) -> None:
    pages = [
        page("a", body="见 [[d]] 与 [[e]]"),
        page("b"),
        page("c"),
        page("d"),
        page("e"),
    ]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c"])

    result = harness.read_wiki_pages(["d", "e"])

    assert [item.id for item in result.pages] == ["d", "e"]
    assert harness.read_rounds == 2


def test_extra_round_rejects_more_than_two_or_unknown_ids(tmp_path: Path) -> None:
    pages = [page("a"), page("b"), page("c"), page("d"), page("e"), page("f")]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c"])

    assert harness.read_wiki_pages(["d", "e", "f"]).code == "selection_size"
    assert harness.read_wiki_pages(["ghost"]).code == "no_valid_ids"

    assert [item.id for item in harness.read_wiki_pages(["d"]).pages] == ["d"]
    assert harness.read_wiki_pages(["e"]).code == "read_rounds_exhausted"


def test_read_pages_counts_tool_calls_and_records_rounds(tmp_path: Path) -> None:
    harness = make_harness(tmp_path, [page("a"), page("b"), page("c")])

    harness.read_wiki_pages(["a", "b", "c"])
    harness.read_wiki_pages(["a"])

    assert harness.tool_calls == {
        "total": 2,
        "prefetch_candidates": 0,
        "read_wiki_pages": 2,
        "read_raw_source": 0,
    }
    assert harness.tool_attempts == 2
    assert harness.read_entries[0]["round"] == 1
    assert harness.read_entries[0]["ok"] is True
    assert harness.read_entries[1]["ok"] is False


def test_raw_source_requires_pages_first_and_linked_path(tmp_path: Path) -> None:
    linked = SourceRef(path="raw/a.md", sha256=HASH)
    pages = [
        page("a", sources=[linked]),
        page("b"),
        page("c"),
    ]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.md").write_text("行一\n行二\n", encoding="utf-8")
    harness = make_harness(tmp_path, pages)

    assert harness.read_raw_source("raw/a.md").code == "raw_before_pages"

    harness.read_wiki_pages(["a", "b", "c"])
    assert harness.read_raw_source("raw/other.md").code == "source_not_linked"
    assert harness.read_raw_source("../a.md").code == "path_outside_raw"
    assert harness.read_raw_source("/etc/passwd").code == "path_outside_raw"


def test_raw_source_rejects_missing_directory_and_bad_suffix(tmp_path: Path) -> None:
    (tmp_path / "raw" / "sub").mkdir(parents=True)
    (tmp_path / "raw" / "pic.png").write_bytes(b"png")
    pages = [
        page("a", sources=[SourceRef("raw/missing.md", HASH)]),
        page("b", sources=[SourceRef("raw/sub", HASH)]),
        page("c", sources=[SourceRef("raw/pic.png", HASH)]),
    ]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c"])

    assert harness.read_raw_source("raw/missing.md").code == "raw_not_found"
    assert harness.read_raw_source("raw/sub").code == "raw_not_file"
    assert harness.read_raw_source("raw/pic.png").code == "unsupported_raw_type"


def test_raw_source_rejects_too_large_and_bad_encoding(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "big.md").write_bytes(b"a" * (1048576 + 1))
    (tmp_path / "raw" / "bad.md").write_bytes(b"\xff\xfe")
    (tmp_path / "raw" / "nul.md").write_bytes(b"a\x00b")
    pages = [
        page("a", sources=[SourceRef("raw/big.md", HASH)]),
        page("b", sources=[SourceRef("raw/bad.md", HASH)]),
        page("c", sources=[SourceRef("raw/nul.md", HASH)]),
        page("d"),
    ]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c", "d"])

    assert harness.read_raw_source("raw/big.md").code == "raw_too_large"
    assert harness.read_raw_source("raw/bad.md").code == "invalid_encoding"
    assert harness.read_raw_source("raw/nul.md").code == "not_text"


def test_raw_source_reads_line_range_and_normalizes_newlines(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.md").write_bytes(b"one\r\ntwo\r\nthree\n")
    pages = [
        page("a", sources=[SourceRef("raw/a.md", HASH)]),
        page("b"),
        page("c"),
    ]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c"])

    whole = harness.read_raw_source("raw/a.md")
    assert whole.text == "one\ntwo\nthree\n"
    assert whole.chars == len(whole.text)

    ranged = harness.read_raw_source("raw/a.md", "L2-L3")
    assert ranged.text == "two\nthree"

    single = harness.read_raw_source("raw/a.md", "L1")
    assert single.text == "one"

    for bad in ("L0", "L3-L1", "L1-L4", "lines", "L1-"):
        assert harness.read_raw_source("raw/a.md", bad).code == "invalid_line_range"


def test_raw_source_is_capped_at_twenty_thousand_chars(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.md").write_text("字" * 25000, encoding="utf-8")
    pages = [page("a", sources=[SourceRef("raw/a.md", HASH)]), page("b"), page("c")]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c"])

    result = harness.read_raw_source("raw/a.md")

    assert result.truncated is True
    assert result.chars == 20000


def test_mock_extra_read_r2_prefers_related_unread_link(tmp_path: Path) -> None:
    pages = [
        page("a", body="定义见 [[d]]。"),
        page("b"),
        page("c"),
        page("d"),
    ]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c"])

    assert mock_extra_read(harness, "问题") == ("pages", ["d"])


def test_mock_extra_read_r3_prefers_summary_with_digit(tmp_path: Path) -> None:
    pages = [
        page("a", body="正文没有数字。"),
        page("b"),
        page("c"),
        Page(id="d", title="D", summary="上限 123 条", body="正文"),
    ]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c"])

    assert mock_extra_read(harness, "上限 123 是多少") == ("pages", ["d"])


def test_mock_extra_read_r3_falls_back_to_first_source(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.md").write_text("source", encoding="utf-8")
    pages = [
        page("a", body="正文没有数字。", sources=[SourceRef("raw/a.md", HASH)]),
        page("b"),
        page("c"),
    ]
    harness = make_harness(tmp_path, pages)
    harness.read_wiki_pages(["a", "b", "c"])

    assert mock_extra_read(harness, "上限 123 是多少") == ("raw", "raw/a.md")
    assert mock_extra_read(harness, "没有数字") is None
