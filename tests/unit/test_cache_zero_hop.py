from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from wikimem.agent import zero_hop_gate
from wikimem.cache_manager import build_static_prefix
from wikimem.config import load_config
from wikimem.graph_engine import read_graph_metrics, scan_wiki
from wikimem.models import (
    ROLE_CORE,
    ROLE_MOC,
    Config,
    Page,
    SourceRef,
    StaticPrefix,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "seed_demo_wiki.py"

SCENARIO1 = "全局排名与角色如何计算"
SCENARIO2 = "精确符号与图扩散怎样互补"
SCENARIO3 = "分层缓存如何配合 PPR 预取"


# ---------------------------------------------------------------------------
# Unit coverage for the gate boundaries
# ---------------------------------------------------------------------------


def make_config(tmp_path: Path, **cache: object) -> Config:
    config = load_config(tmp_path, mock=True, env={})
    return replace(config, cache=replace(config.cache, **cache))


def page(
    page_id: str,
    *,
    title: str = "",
    summary: str = "",
    body: str = "",
    sources: list[SourceRef] | None = None,
    role: str = ROLE_CORE,
) -> Page:
    return Page(
        id=page_id,
        title=title,
        summary=summary,
        body=body,
        sources=list(sources or []),
        role=role,
    )


def test_empty_l1_is_never_eligible(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    decision = zero_hop_gate("缓存", [], [page("a", title="缓存")], config)

    assert decision.eligible is False
    assert decision.page_id is None
    assert decision.best is None
    assert decision.score == 0
    assert decision.second_score == -1
    assert decision.cover == 0.0
    assert decision.n_query_tokens == 1


def test_empty_and_punctuation_queries_have_no_tokens(tmp_path: Path) -> None:
    config = make_config(tmp_path, zero_hop_min_matches=1, zero_hop_min_cover=0.1)
    pages = [page("b", title="缓存"), page("a", title="缓存")]

    empty = zero_hop_gate("", ["b", "a"], pages, config)
    punctuation = zero_hop_gate("，。！？", ["b", "a"], pages, config)

    for decision in (empty, punctuation):
        assert decision.eligible is False
        assert decision.n_query_tokens == 0
        assert decision.score == 0
        assert decision.cover == 0.0
        assert decision.page_id is None
        # argmax over all-zero scores still breaks ties by id.
        assert decision.best == "a"
        assert decision.second_score == 0


def test_equal_top_scores_are_not_eligible(tmp_path: Path) -> None:
    config = make_config(tmp_path, zero_hop_min_matches=1, zero_hop_min_cover=0.1)
    pages = [page("b", title="缓存"), page("a", title="缓存")]

    decision = zero_hop_gate("缓存", ["b", "a"], pages, config)

    assert decision.best == "a"
    assert decision.score == 1
    assert decision.second_score == 1
    assert decision.eligible is False
    assert decision.page_id is None


def test_min_matches_boundary(tmp_path: Path) -> None:
    pages = [page("p", title="缓存机制")]

    hit = zero_hop_gate(
        "缓存机制",
        ["p"],
        pages,
        make_config(tmp_path, zero_hop_min_matches=3, zero_hop_min_cover=0.1),
    )
    miss = zero_hop_gate(
        "缓存机制",
        ["p"],
        pages,
        make_config(tmp_path, zero_hop_min_matches=4, zero_hop_min_cover=0.1),
    )

    assert hit.score == 3 and hit.n_query_tokens == 3
    assert hit.eligible is True and hit.page_id == "p"
    assert miss.score == 3
    assert miss.eligible is False and miss.page_id is None


def test_cover_boundary_uses_ceil(tmp_path: Path) -> None:
    pages = [page("p", title="分层缓存")]

    # |Q|=5, score=3: ceil(0.6*5 - 1e-9) == 3, exactly at the boundary.
    hit = zero_hop_gate(
        "分层缓存机制",
        ["p"],
        pages,
        make_config(tmp_path, zero_hop_min_matches=3, zero_hop_min_cover=0.6),
    )
    # ceil(0.61*5 - 1e-9) == 4: the same score now misses.
    miss = zero_hop_gate(
        "分层缓存机制",
        ["p"],
        pages,
        make_config(tmp_path, zero_hop_min_matches=3, zero_hop_min_cover=0.61),
    )

    assert hit.score == 3 and hit.n_query_tokens == 5
    assert hit.cover == pytest.approx(0.6)
    assert hit.eligible is True
    assert miss.cover == pytest.approx(0.6)
    assert miss.eligible is False


def test_one_l1_page_has_second_score_minus_one(tmp_path: Path) -> None:
    pages = [page("p", title="缓存机制")]
    decision = zero_hop_gate(
        "缓存机制",
        ["p"],
        pages,
        make_config(tmp_path, zero_hop_min_matches=3, zero_hop_min_cover=0.5),
    )

    assert decision.eligible is True
    assert decision.page_id == "p"
    assert decision.second_score == -1


def test_only_visible_text_counts(tmp_path: Path) -> None:
    config = make_config(tmp_path, zero_hop_min_matches=1, zero_hop_min_cover=0.1)
    marked = page(
        "ghost",
        title="缓存",
        summary="摘要",
        body="正文",
        sources=[SourceRef("raw/secret.md", "deadbeef")],
        role=ROLE_MOC,
    )

    invisible = zero_hop_gate(
        "ghost raw secret md deadbeef moc 综述", ["ghost"], [marked], config
    )
    visible = zero_hop_gate(
        "缓存摘要正文",
        ["ghost"],
        [marked],
        make_config(tmp_path, zero_hop_min_matches=3, zero_hop_min_cover=0.6),
    )

    # id, role, and source path/sha256 are rendered nowhere in Tok(p).
    assert invisible.score == 0
    assert invisible.eligible is False
    # The rendered title, L0 summary, and body are visible.
    assert visible.score == 3
    assert visible.eligible is True


def test_summary_counts_only_when_l0_entry_is_visible(tmp_path: Path) -> None:
    config = make_config(tmp_path, zero_hop_min_matches=3, zero_hop_min_cover=0.5)
    pages = [page("p", title="标题", summary="专属摘要", body="正文")]

    hidden = zero_hop_gate("专属摘要", ["p"], pages, config, l0_ids=[])
    shown = zero_hop_gate("专属摘要", ["p"], pages, config, l0_ids=["p"])

    assert hidden.score == 0 and hidden.eligible is False
    assert shown.score == 3 and shown.eligible is True


def test_query_tokens_are_distinct(tmp_path: Path) -> None:
    config = make_config(tmp_path, zero_hop_min_matches=1, zero_hop_min_cover=0.1)
    decision = zero_hop_gate("缓存 缓存 缓存", ["p"], [page("p", title="缓存")], config)

    assert decision.n_query_tokens == 1
    assert decision.score == 1
    assert decision.cover == 1.0
    assert decision.eligible is True


# ---------------------------------------------------------------------------
# Demo calibration guard (seed generator + index)
# ---------------------------------------------------------------------------


def clean_env(**overrides: str) -> dict[str, str]:
    env = os.environ.copy()
    for name in ("WIKIMEM_MOCK", "OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME"):
        env.pop(name, None)
    env["PYTHONHASHSEED"] = "0"
    env.update(overrides)
    return env


def run_cli(
    *arguments: str, cwd: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "wikimem", *arguments],
        cwd=str(cwd),
        env=clean_env() if env is None else env,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.fixture(scope="module")
def demo_workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    workspace = tmp_path_factory.mktemp("wikimem-demo-zero-hop")
    seeded = subprocess.run(
        [sys.executable, str(GENERATOR), "--workspace", str(workspace)],
        cwd=str(REPO_ROOT),
        env=clean_env(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert seeded.returncode == 0, seeded.stderr
    indexed = run_cli(
        "index", "--workspace", str(workspace), "--mock", "--json", cwd=workspace
    )
    assert indexed.returncode == 0, indexed.stderr
    return workspace


@pytest.fixture(scope="module")
def demo_state(
    demo_workspace: Path,
) -> tuple[Config, list[Page], StaticPrefix]:
    config = load_config(demo_workspace, mock=True, env={})
    scan = scan_wiki(demo_workspace)
    pages = sorted(scan.pages, key=lambda entry: entry.id)
    metrics = read_graph_metrics(demo_workspace)
    assert metrics is not None
    prefix = build_static_prefix(pages, metrics, config)
    return config, pages, prefix


def test_demo_gate_scenarios_match_calibration(
    demo_state: tuple[Config, list[Page], StaticPrefix],
) -> None:
    config, pages, prefix = demo_state

    s1 = zero_hop_gate(SCENARIO1, prefix.l1_ids, pages, config, l0_ids=prefix.l0_ids)
    s2 = zero_hop_gate(SCENARIO2, prefix.l1_ids, pages, config, l0_ids=prefix.l0_ids)
    s3 = zero_hop_gate(SCENARIO3, prefix.l1_ids, pages, config, l0_ids=prefix.l0_ids)

    assert prefix.l1_ids.index("cache") == 1

    assert s1.eligible is False
    assert s1.best == "lint"
    assert (s1.score, s1.second_score, s1.n_query_tokens) == (3, 2, 10)
    assert s1.cover == pytest.approx(0.3)
    assert s1.page_id is None

    assert s2.eligible is False
    assert s2.best == "bm25"
    assert (s2.score, s2.second_score, s2.n_query_tokens) == (3, 2, 11)
    assert s2.cover == pytest.approx(3 / 11)
    assert s2.page_id is None

    assert s3.eligible is True
    assert s3.page_id == "cache"
    assert s3.best == "cache"
    assert (s3.score, s3.second_score, s3.n_query_tokens) == (9, 4, 9)
    assert s3.cover == 1.0


def test_s3_query_short_circuits_with_zero_tools(demo_workspace: Path) -> None:
    before = run_cli(
        "status",
        "--workspace",
        str(demo_workspace),
        "--mock",
        "--json",
        cwd=demo_workspace,
    )
    assert before.returncode == 0, before.stderr
    before_sha = json.loads(before.stdout)["cache"]["prefix"]["sha256"]

    result = run_cli(
        "query",
        SCENARIO3,
        "--workspace",
        str(demo_workspace),
        "--mock",
        "--json",
        cwd=demo_workspace,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert list(payload) == ["answer", "trace"]
    trace = payload["trace"]

    assert trace["zero_hop"] is True and trace["hop"] == 0
    assert trace["tool_calls"] == {
        "total": 0,
        "prefetch_candidates": 0,
        "read_wiki_pages": 0,
        "read_raw_source": 0,
    }
    assert trace["seed_recall"] is None
    assert trace["ppr_ranking"] is None
    assert trace["cards"] == []
    assert trace["listwise"] is None
    assert trace["reads"] == []
    assert trace["tool_rounds"] == 0 and trace["read_rounds"] == 0
    assert trace["citation"] == {"cited": ["cache"], "unread": [], "unknown": []}
    assert trace["zero_hop_gate"] == {
        "eligible": True,
        "page_id": "cache",
        "score": 9,
        "second_score": 4,
        "cover": 1.0,
        "n_query_tokens": 9,
        "best": "cache",
    }
    assert trace["cache"]["prefix_sha256"] == before_sha
    assert trace["cache"]["l1_ids"].index("cache") == 1
    assert "[[cache]]" in payload["answer"]
    assert trace["decision_sha256"]
    assert (demo_workspace / ".wikimem" / "traces" / "query.jsonl").is_file()

    after = run_cli(
        "status",
        "--workspace",
        str(demo_workspace),
        "--mock",
        "--json",
        cwd=demo_workspace,
    )
    assert after.returncode == 0, after.stderr
    assert json.loads(after.stdout)["cache"]["prefix"]["sha256"] == before_sha
    assert not list((demo_workspace / ".wikimem").glob("prefix*"))

    lines_before = (
        (demo_workspace / ".wikimem" / "traces" / "query.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    no_trace = run_cli(
        "query",
        SCENARIO3,
        "--workspace",
        str(demo_workspace),
        "--mock",
        "--json",
        "--no-trace",
        cwd=demo_workspace,
    )
    assert no_trace.returncode == 0, no_trace.stderr
    lines_after = (
        (demo_workspace / ".wikimem" / "traces" / "query.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(lines_after) == len(lines_before)


def test_s3_human_output_marks_skipped_stages(demo_workspace: Path) -> None:
    result = run_cli(
        "query",
        SCENARIO3,
        "--workspace",
        str(demo_workspace),
        "--mock",
        cwd=demo_workspace,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout

    for label in ("seeds bm25", "seeds vector", "seeds rrf", "cards", "listwise", "reads"):
        assert f"{label}: skipped (0-hop)" in output
    assert "answer:" in output
    assert "[[cache]]" in output


def test_s3_strict_exits_zero(demo_workspace: Path) -> None:
    result = run_cli(
        "query",
        SCENARIO3,
        "--workspace",
        str(demo_workspace),
        "--mock",
        "--json",
        "--strict",
        cwd=demo_workspace,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["trace"]["zero_hop"] is True
    assert payload["trace"]["citation"]["unread"] == []
    assert payload["trace"]["citation"]["unknown"] == []


@pytest.mark.parametrize("query", [SCENARIO1, SCENARIO2])
def test_scenarios_one_and_two_miss_and_run_the_tool_path(
    demo_workspace: Path, query: str
) -> None:
    result = run_cli(
        "query",
        query,
        "--workspace",
        str(demo_workspace),
        "--mock",
        "--json",
        cwd=demo_workspace,
    )
    assert result.returncode == 0, result.stderr
    trace = json.loads(result.stdout)["trace"]

    assert trace["zero_hop"] is False and trace["hop"] == 1
    assert trace["zero_hop_gate"]["eligible"] is False
    assert trace["zero_hop_gate"]["page_id"] is None
    assert trace["ppr_ranking"] is not None and len(trace["ppr_ranking"]) == 20
    assert trace["cards"]
    assert trace["tool_calls"]["total"] > 0
    assert trace["tool_calls"]["prefetch_candidates"] == 1


def test_mock_query_needs_no_key_and_never_contacts_network(
    demo_workspace: Path,
) -> None:
    canary = "sk-canary-DO-NOT-LEAK"
    env = clean_env(
        OPENAI_API_KEY=canary,
        OPENAI_BASE_URL="http://127.0.0.1:9/v1",
        MODEL_NAME="mock-model",
    )
    result = run_cli(
        "query",
        SCENARIO3,
        "--workspace",
        str(demo_workspace),
        "--mock",
        "--json",
        cwd=demo_workspace,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert canary not in result.stdout
    trace_text = (demo_workspace / ".wikimem" / "traces" / "query.jsonl").read_text(
        encoding="utf-8"
    )
    assert canary not in trace_text
    assert json.loads(result.stdout)["trace"]["zero_hop"] is True
