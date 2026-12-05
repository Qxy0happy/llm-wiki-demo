"""Scenario 2: soft-hypergraph bridging (SPEC §10.3)."""

from __future__ import annotations

from pathlib import Path

from support import cli as _support
import pytest

pytestmark = pytest.mark.acceptance


def test_scenario_2_bridge_recalled_only_by_ppr(indexed: Path) -> None:
    fixture = _support.load_acceptance(indexed)["scenario2"]
    seed_a = fixture["seed_a"]
    seed_b = fixture["seed_b"]
    bridge = fixture["bridge"]
    payload, _ = _support.run_json(
        ["query", fixture["query"], "--workspace", str(indexed), "--mock", "--json"]
    )
    trace = payload["trace"]

    assert trace["zero_hop"] is False
    assert trace["zero_hop_gate"]["eligible"] is False

    seeds = [row["id"] for row in trace["seed_recall"]["rrf"][0:5]]
    assert len(seeds) == 2
    assert seeds == [seed_a, seed_b]
    assert bridge not in seeds

    seed_recall = trace["seed_recall"]
    bm25_rank = {hit["id"]: hit["rank"] for hit in seed_recall["bm25_ranking"]}
    vector_rank = {hit["id"]: hit["rank"] for hit in seed_recall["vector_ranking"]}
    assert bm25_rank[seed_a] == 1 and bm25_rank[seed_b] == 2
    assert vector_rank[seed_a] == 1 and vector_rank[seed_b] == 2

    # The bridge is invisible to both lexical routes but reaches the cards
    # through PPR diffusion from the two seeds.
    assert _support.ranking_score(seed_recall, "bm25", bridge) == 0.0
    assert _support.ranking_score(seed_recall, "vector", bridge) == 0.0

    card = _support.card_for(trace, bridge)
    assert card is not None
    assert card["is_seed"] is False
    assert len(trace["cards"]) <= 15

    assert _support.nonseed_rank(trace, bridge) == 3
    assert _support.nonseed_rank(trace, bridge) <= 5
