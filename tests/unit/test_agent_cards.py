from __future__ import annotations

from wikimem.agent import (
    best_sentences,
    build_cards,
    mock_select,
    render_cards,
    render_mock_answer,
)
from wikimem.models import (
    ROLE_CORE,
    ROLE_MOC,
    CandidateCard,
    GraphMetrics,
    Page,
    PPRRankingEntry,
)


def metrics() -> GraphMetrics:
    return GraphMetrics(
        pagerank={"a": 0.5, "b": 0.3, "c": 0.2},
        node_role={"a": ROLE_CORE, "b": ROLE_MOC, "c": ROLE_CORE},
        in_degrees={"a": 2, "b": 1, "c": 0},
        out_degrees={"a": 0, "b": 3, "c": 1},
    )


def card(
    node: str,
    *,
    ppr: float = 1.0,
    seed: bool = False,
    role: str = ROLE_CORE,
    out: int = 1,
    title: str | None = None,
    summary: str | None = None,
) -> CandidateCard:
    return CandidateCard(
        id=node,
        title=title if title is not None else node,
        summary=summary if summary is not None else "",
        role=role,
        ppr_score=ppr,
        is_seed=seed,
        in_links_count=0,
        out_links_count=out,
    )


def test_cards_have_eight_fields_sorted_and_truncated_to_fifteen() -> None:
    pages = [Page(id=f"p{index:02d}") for index in range(20)]
    ranking = [
        PPRRankingEntry(id=f"p{index:02d}", ppr_score=0.01, is_seed=False)
        for index in range(20)
    ]

    cards = build_cards(pages, metrics(), ranking, [], limit=15)

    assert len(cards) == 15
    assert list(cards[0].to_dict()) == [
        "id",
        "title",
        "summary",
        "role",
        "ppr_score",
        "is_seed",
        "in_links_count",
        "out_links_count",
    ]
    assert [card.id for card in cards] == [f"p{index:02d}" for index in range(15)]


def test_cards_use_directed_degree_counts_and_normalize_negative_zero() -> None:
    pages = [Page(id="a", title="A"), Page(id="b", title="B"), Page(id="c", title="C")]
    ranking = [
        PPRRankingEntry(id="a", ppr_score=-0.0, is_seed=True),
        PPRRankingEntry(id="b", ppr_score=0.2, is_seed=False),
        PPRRankingEntry(id="c", ppr_score=0.2, is_seed=False),
    ]

    cards = {item.id: item for item in build_cards(pages, metrics(), ranking, ["a"])}

    assert cards["a"].ppr_score == 0.0
    assert str(cards["a"].ppr_score) == "0.0"
    assert cards["a"].is_seed is True
    assert cards["b"].in_links_count == 1
    assert cards["b"].out_links_count == 3
    assert cards["c"].in_links_count == 0
    assert cards["c"].out_links_count == 1


def test_card_rendering_is_fixed_three_lines() -> None:
    rendered = render_cards([card("a", ppr=0.1234567, summary="")])

    assert rendered == (
        "[C01] id=a ppr=0.123457 role=核心事实 seed=0 in=0 out=1\n"
        "title: a\n"
        "summary: （无摘要）"
    )


def test_mock_select_matches_appendix_example() -> None:
    cards = [
        card("S1", ppr=0.1363, seed=True, role=ROLE_MOC, out=3),
        card("S2", ppr=0.1363, seed=True, role=ROLE_MOC, out=3),
        card("B", ppr=0.1068, role=ROLE_CORE, out=0),
        card("A", ppr=0.0793, role=ROLE_MOC, out=1),
        card("C", ppr=0.0793, role=ROLE_MOC, out=1),
        card("H", ppr=0.0762, role=ROLE_CORE, out=0),
    ]

    assert [item.id for item in mock_select(cards)] == ["S1", "S2", "B", "H"]


def test_mock_select_filters_zero_dedupes_and_handles_small_pools() -> None:
    cards = [
        card("a", ppr=0.0, role=ROLE_MOC),
        card("b", ppr=0.4, role=ROLE_CORE),
        card("c", ppr=0.3, role=ROLE_CORE),
        card("d", ppr=0.2, role=ROLE_CORE, title="Same", summary="Same"),
        card("e", ppr=0.1, role=ROLE_CORE, title="same", summary="Same"),
    ]

    selected = mock_select(cards)

    assert "a" not in [item.id for item in selected]
    assert [item.id for item in selected].count("e") == 0
    assert [item.id for item in selected] == ["b", "c", "d"]

    assert mock_select([card("x", ppr=0.5)]) == [card("x", ppr=0.5)]


def test_best_sentences_scores_by_query_overlap_then_position() -> None:
    body = "无关句子。缓存策略说明。缓存策略的边界。"
    selected = best_sentences(body, ["缓存", "策略"], 2)

    assert selected == ["缓存策略说明", "缓存策略的边界"]


def test_best_sentences_dedupes_clipped_text() -> None:
    long = "缓存" + "甲" * 200
    selected = best_sentences(f"{long}。{long}。", ["缓存"], 3)

    assert len(selected) == 1
    assert selected[0].endswith("…")
    assert len(selected[0]) == 120


def test_mock_answer_has_bullets_and_sorted_citations() -> None:
    pages = [
        Page(id="b", title="B 页", summary="摘要 B", body="正文 B。"),
        Page(id="a", title="A 页", summary="", body="正文 A。"),
    ]

    answer = render_mock_answer("正文", pages)

    assert answer.startswith("以下根据已读取的 wiki 页面整理：")
    assert "- [[b]] B 页：摘要 B" in answer
    assert "- [[a]] A 页：正文 A" in answer
    assert "  关键：" in answer
    assert answer.endswith("## 引用\n- [[a]]\n- [[b]]")


def test_mock_answer_without_reads_uses_fixed_fallback() -> None:
    answer = render_mock_answer("x", [])

    assert answer == "未能在预算内完成检索，无法可靠回答该问题。\n\n## 引用\n（无）"


def test_check_citations_separates_unread_from_unknown() -> None:
    from wikimem.agent import check_citations

    result = check_citations(
        "[[a]] [[b]] [[ghost]] [[a]]", allowed=["a"], known=["a", "b"]
    )

    assert result == {
        "cited": ["a", "b", "ghost"],
        "unread": ["b"],
        "unknown": ["ghost"],
    }
