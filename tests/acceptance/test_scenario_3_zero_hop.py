"""Scenario 3: L1 zero-hop answer (SPEC §10.4)."""

from __future__ import annotations

from pathlib import Path

from support import cli as _support
import pytest

pytestmark = pytest.mark.acceptance

PAGE = "cache"


def _status(workspace: Path, top_n: str = "0") -> dict:
    payload, _ = _support.run_json(
        [
            "status",
            "--workspace",
            str(workspace),
            "--mock",
            "--json",
            "--top-n",
            top_n,
        ]
    )
    return payload


def test_scenario_3_zero_hop_uses_l1(indexed: Path) -> None:
    fixture = _support.load_acceptance(indexed)["scenario3"]
    assert fixture["page"] == PAGE

    before = _status(indexed)
    assert before["cache"]["stale"] is False
    l1_pages = before["cache"]["l1"]["pages"]
    assert l1_pages.index(PAGE) == 1
    pagerank_desc = [row["id"] for row in before["graph_metrics"]["pagerank"]["top"]]
    assert len(pagerank_desc) == 20
    assert set(l1_pages) == set(pagerank_desc[:8])
    prefix_sha256 = before["cache"]["prefix"]["sha256"]
    assert len(prefix_sha256) == 64

    payload, _ = _support.run_json(
        [
            "query",
            fixture["query"],
            "--workspace",
            str(indexed),
            "--mock",
            "--json",
        ]
    )
    trace = payload["trace"]
    answer = payload["answer"]

    gate = trace["zero_hop_gate"]
    assert gate["eligible"] is True
    assert gate["page_id"] == PAGE
    assert gate["score"] == 9
    assert gate["second_score"] == 4
    assert gate["n_query_tokens"] == 9
    assert gate["cover"] == 1.0
    assert gate["best"] == PAGE
    # Integer form of the configured thresholds (SPEC §5.6/§10.4).
    assert gate["score"] >= 3
    assert 5 * gate["score"] >= 3 * gate["n_query_tokens"]
    assert gate["score"] > gate["second_score"]

    assert trace["zero_hop"] is True
    assert trace["hop"] == 0
    assert trace["tool_calls"] == {
        "total": 0,
        "prefetch_candidates": 0,
        "read_wiki_pages": 0,
        "read_raw_source": 0,
    }
    assert trace["ppr_ranking"] is None
    assert trace["cards"] == []
    assert trace["listwise"] is None
    assert trace["reads"] == []
    assert trace["seed_recall"] is None

    assert f"[[{PAGE}]]" in answer
    assert trace["citation"]["unread"] == []
    assert trace["citation"]["unknown"] == []

    assert trace["cache"]["prefix_sha256"] == prefix_sha256
    after = _status(indexed)
    assert after["cache"]["prefix"]["sha256"] == prefix_sha256
    assert after["cache"]["l1"]["pages"].index(PAGE) == 1
