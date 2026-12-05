"""Scenario 1: generalized-hub anti-hijack (SPEC §10.2)."""

from __future__ import annotations

from pathlib import Path

from support import cli as _support
import pytest

pytestmark = pytest.mark.acceptance

EXPECTED_SEEDS = ["metrics", "lint", "cache", "bm25"]
HUB = "arch"
BRIDGE = "bridge"


def _query(workspace: Path, query: str) -> dict:
    payload, _ = _support.run_json(
        ["query", query, "--workspace", str(workspace), "--mock", "--json"]
    )
    return payload


def test_scenario_1_beta_one_penalizes_hub(indexed: Path) -> None:
    fixture = _support.load_acceptance(indexed)["scenario1"]
    assert fixture["hub"] == HUB and fixture["bridge"] == BRIDGE
    trace = _query(indexed, fixture["query"])["trace"]

    assert len(trace["ppr_ranking"]) == 20
    assert trace["zero_hop"] is False
    assert trace["zero_hop_gate"]["eligible"] is False

    seeds = [row["id"] for row in trace["seed_recall"]["rrf"][0:5]]
    assert seeds == EXPECTED_SEEDS
    assert len(seeds) == 4
    assert {HUB, BRIDGE}.isdisjoint(seeds)

    # The hub is pushed down among non-seed nodes; the bridge is not.
    assert _support.nonseed_rank(trace, HUB) == 15
    assert _support.nonseed_rank(trace, HUB) > 3
    assert _support.nonseed_rank(trace, BRIDGE) == 1
    assert _support.ppr_score(trace, HUB) < _support.ppr_score(trace, BRIDGE)

    # At rank 15 among non-seeds the hub misses the Top-15 card window.
    card_ids = [card["id"] for card in trace["cards"]]
    assert HUB not in card_ids
    assert _support.card_for(trace, BRIDGE) is not None


def test_scenario_1_beta_zero_control(indexed: Path) -> None:
    fixture = _support.load_acceptance(indexed)["scenario1"]
    config = indexed / "wikimem.yaml"
    try:
        config.write_text("ppr:\n  beta: 0\n", encoding="utf-8")
        trace = _query(indexed, fixture["query"])["trace"]
    finally:
        config.unlink(missing_ok=True)

    assert len(trace["ppr_ranking"]) == 20
    assert trace["zero_hop"] is False
    assert trace["zero_hop_gate"]["eligible"] is False

    seeds = [row["id"] for row in trace["seed_recall"]["rrf"][0:5]]
    assert seeds == EXPECTED_SEEDS

    # Without the inverse-degree penalty the hub wins the non-seed ranking,
    # proving the β=1 result comes from β, not from topological unreachability.
    assert _support.nonseed_rank(trace, HUB) == 1
    assert _support.nonseed_rank(trace, HUB) <= 3
    assert _support.ppr_score(trace, HUB) > _support.ppr_score(trace, BRIDGE)
