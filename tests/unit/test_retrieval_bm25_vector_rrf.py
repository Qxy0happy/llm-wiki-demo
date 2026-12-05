from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from wikimem.config import load_config
from wikimem.errors import StaleMetricsError
from wikimem.models import Page, RouteHit
from wikimem.retrieval import (
    _table_from_payload,
    bm25_ranking,
    build_mock_payload,
    build_seed_recall,
    fuse_seeds,
    load_mock_embeddings,
    prepare_body,
    vector_ranking,
)

GOLDENS = json.loads(
    (Path(__file__).resolve().parent.parent / "fixtures" / "pure_goldens.json").read_text(
        encoding="utf-8"
    )
)["rrf_6"]

DOCS = {
    "arch": ("系统架构", "整体分层架构与模块边界。", ""),
    "bm25": ("BM25 检索", "基于词频的精确符号召回。", ""),
    "bridge": ("软超图桥接", "多个种子共同指向的隐式机制页。", ""),
    "cache": ("分层缓存", "L0 与 L1 的缓存分层与命中策略。", "无关正文。" * 5),
    "edge": ("边缘页", "低入度的长尾节点。", "附录：缓存预热脚本。"),
    "ppr": ("PPR 图预取", "个性化 PageRank 的种子扩散与候选召回。", ""),
}
QUERY = "分层缓存如何配合 PPR 预取"


def pages() -> list[Page]:
    return [
        Page(id=node, title=title, summary=summary, body=body)
        for node, (title, summary, body) in sorted(DOCS.items())
    ]


def table(items: list[Page]):
    return _table_from_payload(build_mock_payload(items), rebuilt=False, reason=None)


def config():
    return load_config(Path("."), mock=True, env={})


def test_six_document_bm25_matches_reference() -> None:
    hits = bm25_ranking(pages(), QUERY, config())

    assert [(hit.id, hit.score) for hit in hits] == [
        ("ppr", 4.341797774871382),
        ("cache", 4.051613968066306),
        ("arch", 0.8763125827836289),
        ("edge", 0.652371437183262),
    ]
    assert [hit.rank for hit in hits] == [1, 2, 3, 4]


def test_six_document_vector_matches_reference() -> None:
    hits = vector_ranking(table(pages()), QUERY, config())

    assert [(hit.id, hit.score) for hit in hits] == [
        ("cache", 0.512989176042577),
        ("ppr", 0.23094010767585027),
        ("arch", 0.11547005383792514),
    ]
    assert hits[0].rank == 1


def test_six_document_rrf_matches_reference_and_weights_sum_to_one() -> None:
    cfg = config()
    items = pages()
    bm25_hits = bm25_ranking(items, QUERY, cfg)
    vector_hits = vector_ranking(table(items), QUERY, cfg)

    fused = fuse_seeds(bm25_hits, vector_hits, rrf_k=60, top_k_seeds=5)

    expected = GOLDENS["fused"]
    assert [(hit.node_id, hit.rrf_score) for hit in fused] == [
        (row["id"], row["rrf_score"]) for row in expected
    ]
    assert [hit.seed_weight for hit in fused] == pytest.approx(
        [row["seed_weight"] for row in expected]
    )
    assert sum(hit.seed_weight for hit in fused) == pytest.approx(1.0)
    assert fused[0].bm25_rank == expected[0]["bm25_rank"]
    assert fused[0].vector_rank == expected[0]["vector_rank"]
    assert [hit.node_id for hit in fused if hit.seed_weight > 0] == GOLDENS["seed_ids"]


def test_empty_corpus_or_query_returns_no_hits() -> None:
    cfg = config()

    assert bm25_ranking([], "缓存", cfg) == []
    assert bm25_ranking(pages(), "，。", cfg) == []
    assert bm25_ranking([Page(id="empty")], "缓存", cfg) == []
    empty_table = table([])
    assert vector_ranking(empty_table, "缓存", cfg) == []
    assert vector_ranking(table(pages()), "", cfg) == []


def test_empty_routes_fall_back_to_no_seeds() -> None:
    cfg = config()
    items = [Page(id="a", title="", summary="", body="")]
    recall = build_seed_recall(items, table(items), "，。", cfg)

    assert recall.bm25_ranking == []
    assert recall.vector_ranking == []
    assert recall.rrf == []
    assert recall.empty_routes == ["bm25", "vector"]
    assert recall.fallback == "no_seeds"


def test_one_empty_route_still_produces_seeds() -> None:
    cfg = config()
    items = [
        Page(id="a", title="标题", summary="摘要", body="缓存"),
        Page(id="b", title="甲", summary="乙", body="丙"),
        Page(id="c", title="丁", summary="戊", body="己"),
    ]
    recall = build_seed_recall(items, table(items), "缓存", cfg)

    assert recall.bm25_ranking
    assert recall.vector_ranking == []
    assert recall.empty_routes == ["vector"]
    assert recall.fallback is None
    assert [hit.node_id for hit in recall.rrf] == ["a"]


def test_prepare_body_rewrites_links_frontmatter_and_html() -> None:
    body = (
        "---\nid: a\n---\n"
        "见 [[cache|分层缓存]] 与 [[ppr]]。\n"
        "[文档](https://example.com) ![图](img.png)\n"
        "<span>标签</span>\n"
    )

    prepared = prepare_body(body)

    assert "分层缓存 cache" in prepared
    assert "ppr" in prepared
    assert "文档" in prepared and "图" in prepared
    assert "<span>" not in prepared
    assert "id: a" not in prepared


def test_rrf_orders_ties_by_node_id() -> None:
    left = [RouteHit("b", 1.0, 1), RouteHit("a", 0.5, 2)]
    right = [RouteHit("a", 1.0, 1), RouteHit("b", 0.5, 2)]

    fused = fuse_seeds(left, right, rrf_k=60, top_k_seeds=5)

    assert [hit.node_id for hit in fused] == ["a", "b"]


def test_load_mock_embeddings_rejects_missing_and_stale_cache(tmp_path: Path) -> None:
    items = pages()
    with pytest.raises(StaleMetricsError):
        load_mock_embeddings(tmp_path, items)

    from wikimem.retrieval import ensure_mock_embeddings

    ensure_mock_embeddings(tmp_path, items)
    loaded = load_mock_embeddings(tmp_path, items)
    assert loaded.ids == [page.id for page in items]
    assert loaded.rebuilt is False

    changed = list(items)
    changed[0] = Page(id=changed[0].id, title="改过的标题", summary="改过")
    with pytest.raises(StaleMetricsError):
        load_mock_embeddings(tmp_path, changed)


def test_load_mock_embeddings_rejects_damaged_file(tmp_path: Path) -> None:
    from wikimem.retrieval import ensure_mock_embeddings

    ensure_mock_embeddings(tmp_path, pages())
    path = tmp_path / ".wikimem" / "embeddings.npz"
    path.write_bytes(b"not an npz archive")

    with pytest.raises(StaleMetricsError):
        load_mock_embeddings(tmp_path, pages())


def test_vector_similarity_is_elementwise_not_matrix_product() -> None:
    table_obj = table(pages())
    cfg = config()
    hits = vector_ranking(table_obj, QUERY, cfg)

    positions = {token: index for index, token in enumerate(table_obj.vocab)}
    vector = np.zeros(table_obj.dim)
    from wikimem.tokenizer import tokenize

    for token in tokenize(QUERY):
        position = positions.get(token)
        if position is not None:
            vector[position] += 1.0
    vector = vector / np.sqrt(float(np.dot(vector, vector)))
    expected = (table_obj.vectors * vector).sum(axis=1)
    assert hits[0].score == pytest.approx(float(expected.max()))


def test_rrf_keeps_union_but_weights_only_selected_seeds() -> None:
    left = [RouteHit(f"n{index}", 1.0, index) for index in range(1, 9)]

    fused = fuse_seeds(left, [], rrf_k=60, top_k_seeds=5)

    assert [hit.node_id for hit in fused] == [f"n{index}" for index in range(1, 9)]
    assert [hit.seed_weight for hit in fused[5:]] == [0.0, 0.0, 0.0]
    assert sum(hit.seed_weight for hit in fused) == pytest.approx(1.0)
    assert fused[0].vector_rank is None
    assert fused[0].bm25_rank == 1
