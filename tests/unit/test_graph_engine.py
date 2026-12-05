from __future__ import annotations

import json
from pathlib import Path

import pytest

from wikimem.config import load_config
from wikimem.graph_engine import (
    build_graph,
    compute_content_digest,
    compute_global_pagerank,
    compute_hits,
    node_roles,
    personalized_pagerank,
    scan_wiki,
)
from wikimem.models import ROLE_CORE, ROLE_MOC

V = ["S1", "S2", "H", "B", "A", "C"]
E = [
    ("S1", "H"),
    ("S1", "B"),
    ("S1", "A"),
    ("S2", "H"),
    ("S2", "B"),
    ("S2", "C"),
    ("A", "H"),
    ("C", "H"),
]


def make_workspace(tmp_path: Path) -> Path:
    (tmp_path / "wiki").mkdir(parents=True)
    return tmp_path


def write_page(workspace: Path, name: str, text: str) -> Path:
    path = workspace / "wiki" / name
    path.write_text(text, encoding="utf-8")
    return path


def write_bytes(workspace: Path, name: str, payload: bytes) -> Path:
    path = workspace / "wiki" / name
    path.write_bytes(payload)
    return path


def test_scan_parses_links_skips_code_and_anchors(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    write_page(
        workspace,
        "a.md",
        "---\n"
        "id: a\n"
        'title: "[[ghost-front]]"\n'
        "---\n"
        "[[b]]\n"
        "[[#Sec]]\n"
        "[[missing]]\n"
        "\n"
        "```python\n"
        "[[ghost]]\n"
        "```\n"
        "\n"
        "inline `[[ghost2]]` ignored\n"
        "\n"
        "\\[[ghost3]] escaped\n"
        "![[b]] again\n"
        "[[b#Section]]\n",
    )
    write_page(workspace, "b.md", "---\nid: b\n---\n[[a|A]] and [[b]]\n")

    scan = scan_wiki(workspace)

    assert [page.id for page in scan.pages] == ["a", "b"]
    assert scan.edges == [("a", "b"), ("b", "a")]
    assert [(link.source_id, link.target, link.line) for link in scan.dead_links] == [
        ("a", "missing", 7)
    ]
    assert scan.duplicate_ids == []
    assert scan.skipped == []


def test_scan_resolves_stem_and_frontmatter_aliases(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    write_page(
        workspace,
        "alpha-page.md",
        "---\nid: alpha\naliases: [Old Alpha, 综述]\n---\n[[beta]]\n",
    )
    write_page(
        workspace,
        "beta-file.md",
        "---\nid: beta\n---\n[[alpha-page]] [[Old Alpha]] [[综述]] [[Beta-File]]\n",
    )

    scan = scan_wiki(workspace)

    assert scan.edges == [("alpha", "beta"), ("beta", "alpha")]
    assert scan.alias_shadowed == []
    assert scan.dead_links == []


def test_scan_records_alias_shadowing(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    write_page(workspace, "a.md", "---\nid: a\naliases: [shared, Unique A]\n---\n")
    write_page(workspace, "b.md", "---\nid: b\naliases: [shared, Unique B]\n---\n")
    write_page(workspace, "c.md", "---\nid: c\n---\n[[shared]] [[Unique B]]\n")

    scan = scan_wiki(workspace)

    assert scan.alias_shadowed == ["shared"]
    assert scan.edges == [("c", "a"), ("c", "b")]


def test_scan_skips_invalid_pages_with_reasons(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    write_page(workspace, "good.md", "---\nid: good\ntitle: Good\n---\nbody\n")
    write_page(workspace, "bad-id.md", "---\nid: bad|id\n---\nbody\n")
    write_page(workspace, "bad-yaml.md", "---\nid: [unclosed\n---\nbody\n")
    write_bytes(workspace, "bad-utf8.md", b"\xff\xfe not utf8")

    scan = scan_wiki(workspace)

    assert [page.id for page in scan.pages] == ["good"]
    reasons = {skipped.path: skipped.reason for skipped in scan.skipped}
    assert reasons == {
        "wiki/bad-id.md": "invalid_id",
        "wiki/bad-yaml.md": "invalid_frontmatter",
        "wiki/bad-utf8.md": "invalid_encoding",
    }


def test_scan_reports_duplicate_ids(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    write_page(workspace, "one.md", "---\nid: dup\n---\n")
    write_page(workspace, "two.md", "---\nid: dup\n---\n")

    scan = scan_wiki(workspace)

    assert scan.duplicate_ids == ["dup"]


def test_scan_ignores_dotfiles_tmp_and_subdirectories(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    write_page(workspace, "page.md", "---\nid: page\n---\n")
    write_page(workspace, ".hidden.md", "---\nid: hidden\n---\n")
    write_page(workspace, "draft.md.tmp", "---\nid: draft\n---\n")
    (workspace / "wiki" / "nested").mkdir()
    (workspace / "wiki" / "nested" / "inner.md").write_text(
        "---\nid: inner\n---\n", encoding="utf-8"
    )

    scan = scan_wiki(workspace)

    assert [page.id for page in scan.pages] == ["page"]


def test_scan_frontmatter_id_falls_back_to_stem(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    write_page(workspace, "stem-name.md", "---\ntitle: T\n---\nbody\n")
    write_page(workspace, "blank-id.md", "---\nid: '   '\n---\nbody\n")

    scan = scan_wiki(workspace)

    assert [page.id for page in scan.pages] == ["blank-id", "stem-name"]


def test_hashes_follow_raw_bytes_and_normalized_content(tmp_path: Path) -> None:
    lf = make_workspace(tmp_path / "lf")
    crlf = make_workspace(tmp_path / "crlf")
    text = "---\nid: p\ntitle: T\n---\nbody\n"
    write_page(lf, "p.md", text)
    write_bytes(crlf, "p.md", text.replace("\n", "\r\n").encode("utf-8"))

    lf_scan = scan_wiki(lf)
    crlf_scan = scan_wiki(crlf)

    assert lf_scan.content_digest == crlf_scan.content_digest
    assert lf_scan.wiki_state_hash != crlf_scan.wiki_state_hash
    assert compute_content_digest(lf_scan.pages) == lf_scan.content_digest


def test_six_node_hits_matches_reference() -> None:
    graph = build_graph(V, E)
    hits = compute_hits(graph)

    assert hits.iterations == 11
    assert hits.converged is True
    assert hits.degenerate is False
    expected_hub = {"S1": 2, "S2": 2, "H": 0, "B": 0, "A": 1, "C": 1}
    expected_auth = {"S1": 0, "S2": 0, "H": 3, "B": 2, "A": 1, "C": 1}
    for node in V:
        assert hits.hub[node] == pytest.approx(expected_hub[node] / 10**0.5, abs=1e-8)
        assert hits.auth[node] == pytest.approx(
            expected_auth[node] / 15**0.5, abs=1e-8
        )

    roles = node_roles(hits, V)
    assert {node for node in V if roles[node] == ROLE_MOC} == {"S1", "S2", "A", "C"}
    assert {node for node in V if roles[node] == ROLE_CORE} == {"H", "B"}


def test_six_node_global_pagerank_matches_reference() -> None:
    graph = build_graph(V, E)
    pagerank, iterations, converged = compute_global_pagerank(graph)

    assert iterations == 36
    assert converged is True
    expected = {
        "A": 0.12870727,
        "B": 0.1304695,
        "C": 0.12870727,
        "H": 0.23987068,
        "S1": 0.18612264,
        "S2": 0.18612264,
    }
    for node, value in expected.items():
        assert pagerank[node] == pytest.approx(value, abs=1e-8)
    assert sorted(pagerank, key=lambda node: (-pagerank[node], node)) == [
        "H",
        "S1",
        "S2",
        "B",
        "A",
        "C",
    ]


def test_six_node_ppr_beta_one_and_zero_match_reference() -> None:
    seeds = {"S1": 0.5, "S2": 0.5}

    one = personalized_pagerank(V, E, seeds, beta=1.0)
    assert one.iterations == 33
    assert one.converged is True
    assert [entry.id for entry in one.ranking] == ["S1", "S2", "B", "A", "C", "H"]
    assert one.scores["S1"] == pytest.approx(0.1363, abs=1e-4)
    assert one.scores["H"] == pytest.approx(0.0762, abs=1e-4)
    assert one.scores["B"] == pytest.approx(0.1068, abs=1e-4)
    assert one.scores["H"] < one.scores["B"]
    assert [entry.is_seed for entry in one.ranking] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]

    zero = personalized_pagerank(V, E, seeds, beta=0.0)
    assert zero.iterations == 28
    assert [entry.id for entry in zero.ranking] == ["S1", "S2", "H", "B", "A", "C"]
    assert zero.scores["H"] == pytest.approx(0.2062, abs=1e-4)
    assert zero.scores["H"] > zero.scores["B"]


def test_degrees_are_bidirectional_neighbor_counts() -> None:
    graph = build_graph(V, E)
    degrees = {node: graph.degrees[graph.index[node]] for node in V}
    assert degrees == {"S1": 3, "S2": 3, "H": 4, "B": 2, "A": 2, "C": 2}


def test_mutual_pair_folds_into_one_bidirectional_edge() -> None:
    graph = build_graph(["a", "b"], [("a", "b"), ("b", "a")])
    assert graph.edges == ((0, 1), (1, 0))
    assert graph.bidir_neighbors == ((1,), (0,))
    assert graph.degrees == (1, 1)


def test_no_edge_graph_hits_is_degenerate_and_roles_are_core() -> None:
    graph = build_graph(["a", "b"], [])
    hits = compute_hits(graph)
    assert hits.degenerate is True
    assert hits.hub == {"a": 0.0, "b": 0.0}
    assert hits.auth == {"a": 0.0, "b": 0.0}
    assert all(role == ROLE_CORE for role in node_roles(hits, ["a", "b"]).values())

    pagerank, iterations, converged = compute_global_pagerank(graph)
    assert iterations == 1 and converged is True
    assert pagerank == {"a": 0.5, "b": 0.5}


def test_empty_graph_has_neutral_metrics() -> None:
    hits = compute_hits(build_graph([], []))
    assert hits.iterations == 0 and hits.converged is True and hits.degenerate is True
    assert compute_global_pagerank(build_graph([], [])) == ({}, 0, True)


def test_index_writes_canonical_sorted_metrics_with_trailing_newline(
    tmp_path: Path,
) -> None:
    from wikimem.compiler import run_index

    workspace = make_workspace(tmp_path)
    write_page(workspace, "a.md", "---\nid: a\ntitle: A\n---\n[[b]]\n")
    write_page(workspace, "b.md", "---\nid: b\ntitle: B\n---\n[[a]]\n")

    config = load_config(workspace, mock=True, env={})
    first = run_index(workspace=workspace, config=config, top_n=10)
    raw_first = (workspace / ".wikimem" / "graph_metrics.json").read_bytes()
    first_dict = json.loads(raw_first)
    expected_keys = {
        "schema_version",
        "wiki_state_hash",
        "content_digest",
        "pagerank",
        "pagerank_alpha",
        "pagerank_iterations",
        "pagerank_converged",
        "hits_hub",
        "hits_auth",
        "hits_iterations",
        "hits_converged",
        "hits_degenerate",
        "node_role",
        "degrees",
        "in_degrees",
        "out_degrees",
    }
    assert set(first_dict) == expected_keys
    assert first_dict["pagerank_alpha"] == 0.15
    assert first_dict["wiki_state_hash"] == first.wiki_state_hash
    canonical = (
        json.dumps(
            first_dict, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        + b"\n"
    )
    assert raw_first == canonical
    assert not list((workspace / ".wikimem").glob("*.tmp"))

    second = run_index(workspace=workspace, config=config, top_n=10)
    raw_second = (workspace / ".wikimem" / "graph_metrics.json").read_bytes()
    assert raw_second == raw_first
    assert second.embeddings["rebuilt"] is False
    assert not (workspace / ".wikimem" / "traces").exists()


def test_dead_link_target_excludes_anchor_and_self_links_drop(
    tmp_path: Path,
) -> None:
    workspace = make_workspace(tmp_path)
    write_page(
        workspace,
        "a.md",
        "---\nid: a\n---\n[[a]]\n[[nowhere#section]]\n",
    )

    scan = scan_wiki(workspace)

    assert scan.edges == []
    assert [(link.source_id, link.target, link.line) for link in scan.dead_links] == [
        ("a", "nowhere", 5)
    ]
