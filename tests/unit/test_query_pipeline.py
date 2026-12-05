from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from wikimem.agent import run_query
from wikimem.compiler import run_index
from wikimem.config import load_config
from wikimem.errors import StaleMetricsError
from wikimem.models import Config

TRACE_FILE = Path(".wikimem") / "traces" / "query.jsonl"


def write_page(workspace: Path, node: str, title: str, summary: str, body: str) -> None:
    (workspace / "wiki").mkdir(exist_ok=True)
    text = (
        f"---\nid: {node}\ntitle: {title}\nsummary: {summary}\n"
        "updated_at: 2026-12-04\ngenerator: mock-v1\n---\n"
        f"{body}\n"
    )
    (workspace / "wiki" / f"{node}.md").write_text(text, encoding="utf-8")


def build_workspace(tmp_path: Path) -> tuple[Path, Config]:
    workspace = tmp_path
    write_page(
        workspace, "a", "缓存分层", "缓存分层与命中策略。", "缓存分层说明。见 [[b]]。"
    )
    write_page(workspace, "b", "PPR 扩散", "图扩散与候选召回。", "PPR 在双向图上扩散。")
    write_page(workspace, "c", "边缘页", "低入度长尾节点。", "边缘页说明，见 [[a]]。")
    write_page(workspace, "d", "目录", "导航入口。", "目录页，见 [[a]]。")
    config = load_config(workspace, mock=True, env={})
    run_index(workspace=workspace, config=config, top_n=10)
    return workspace, config


def test_query_returns_answer_cards_seeds_reads_and_trace(tmp_path: Path) -> None:
    workspace, config = build_workspace(tmp_path)

    result = run_query(
        workspace=workspace,
        config=config,
        query="缓存分层如何工作",
        top_n=15,
    )

    trace = result.trace
    assert result.status == "ok"
    assert result.answer
    assert trace is not None
    assert trace.mode == "mock"
    assert trace.zero_hop is False and trace.hop == 1
    assert trace.zero_hop_gate is not None
    assert trace.zero_hop_gate.eligible is False
    assert trace.zero_hop_gate.page_id is None
    assert trace.zero_hop_gate.best == "a"
    assert trace.zero_hop_gate.score == 3
    assert trace.zero_hop_gate.second_score == 0
    assert trace.zero_hop_gate.cover == pytest.approx(3 / 7)
    assert trace.zero_hop_gate.n_query_tokens == len(trace.tokens)
    assert trace.seed_recall is not None
    assert trace.seed_recall.rrf
    assert trace.ppr_ranking is not None
    assert len(trace.ppr_ranking) == 4
    assert trace.card_total == 4
    assert trace.card_truncated is False
    assert trace.cards
    assert all(len(card.to_dict()) == 8 for card in trace.cards)
    assert trace.listwise is not None
    assert trace.listwise["selected"]
    assert trace.read_rounds >= 1
    assert trace.tool_calls == {
        "total": 2,
        "prefetch_candidates": 1,
        "read_wiki_pages": 1,
        "read_raw_source": 0,
    }
    assert trace.reads[0]["round"] == 1
    assert trace.citation["unread"] == []
    assert trace.citation["unknown"] == []
    assert trace.citation["cited"]
    assert trace.answer_sha256
    assert trace.answer_chars == len(result.answer)
    assert trace.decision_sha256


def test_query_is_deterministic_apart_from_timing(tmp_path: Path) -> None:
    workspace, config = build_workspace(tmp_path)

    first = run_query(
        workspace=workspace, config=config, query="缓存分层如何工作", top_n=15
    )
    second = run_query(
        workspace=workspace, config=config, query="缓存分层如何工作", top_n=15
    )

    assert first.trace.decision_sha256 == second.trace.decision_sha256

    lines = (workspace / TRACE_FILE).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    left = json.loads(lines[0])
    right = json.loads(lines[1])
    left.pop("timing_ms")
    right.pop("timing_ms")
    assert left == right


def test_no_trace_flag_skips_the_jsonl(tmp_path: Path) -> None:
    workspace, config = build_workspace(tmp_path)

    result = run_query(
        workspace=workspace,
        config=config,
        query="缓存",
        top_n=15,
        no_trace=True,
    )

    assert result.trace is not None
    assert not (workspace / TRACE_FILE).exists()


def test_empty_query_produces_no_seeds_without_raising(tmp_path: Path) -> None:
    workspace, config = build_workspace(tmp_path)

    result = run_query(workspace=workspace, config=config, query="", top_n=15)

    trace = result.trace
    assert trace is not None
    assert trace.seed_recall is not None
    assert trace.seed_recall.rrf == []
    assert trace.seed_recall.empty_routes == ["bm25", "vector"]
    assert trace.seed_recall.fallback == "no_seeds"
    assert trace.tokens == []
    assert trace.ppr_ranking is not None and len(trace.ppr_ranking) == 4
    assert trace.status == "ok"

    punctuation = run_query(workspace=workspace, config=config, query="，。", top_n=15)
    assert punctuation.trace is not None
    assert punctuation.trace.seed_recall is not None
    assert punctuation.trace.seed_recall.fallback == "no_seeds"


def test_query_rejects_stale_metrics(tmp_path: Path) -> None:
    workspace, config = build_workspace(tmp_path)
    write_page(workspace, "a", "改过的标题", "改过的摘要。", "改过的正文。")

    with pytest.raises(StaleMetricsError):
        run_query(workspace=workspace, config=config, query="缓存", top_n=15)


def test_query_rejects_missing_embeddings(tmp_path: Path) -> None:
    workspace, config = build_workspace(tmp_path)
    (workspace / ".wikimem" / "embeddings.npz").unlink()

    with pytest.raises(StaleMetricsError):
        run_query(workspace=workspace, config=config, query="缓存", top_n=15)


def test_trace_enabled_false_skips_the_jsonl(tmp_path: Path) -> None:
    workspace, config = build_workspace(tmp_path)
    disabled = replace(config, trace=replace(config.trace, enabled=False))

    result = run_query(workspace=workspace, config=disabled, query="缓存", top_n=15)

    assert result.trace is not None
    assert result.trace.decision_sha256
    assert not (workspace / TRACE_FILE).exists()


def test_trace_enabled_default_still_writes(tmp_path: Path) -> None:
    workspace, config = build_workspace(tmp_path)

    run_query(workspace=workspace, config=config, query="缓存", top_n=15)

    assert (workspace / TRACE_FILE).is_file()
