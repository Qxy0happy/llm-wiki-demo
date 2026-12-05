from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TRACE_FILE = Path(".wikimem") / "traces" / "query.jsonl"


def run_cli(*arguments: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name in ("WIKIMEM_MOCK", "OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME"):
        env.pop(name, None)
    env["PYTHONHASHSEED"] = "0"
    return subprocess.run(
        [sys.executable, "-m", "wikimem", *arguments],
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def build_workspace(workspace: Path) -> None:
    (workspace / "wiki").mkdir()
    pages = {
        "a": ("缓存分层", "缓存分层与命中策略。", "缓存分层说明，见 [[b]]。"),
        "b": ("PPR 扩散", "图扩散与候选召回。", "PPR 在双向图上扩散，见 [[a]]。"),
        "c": ("边缘页", "低入度长尾节点。", "边缘页说明，见 [[a]]。"),
        "d": ("目录", "导航入口。", "目录页，见 [[a]]。"),
    }
    for node, (title, summary, body) in pages.items():
        (workspace / "wiki" / f"{node}.md").write_text(
            f"---\nid: {node}\ntitle: {title}\nsummary: {summary}\n---\n{body}\n",
            encoding="utf-8",
        )
    result = run_cli(
        "index", "--workspace", str(workspace), "--mock", "--json", cwd=workspace
    )
    assert result.returncode == 0, result.stderr


def test_query_json_envelope_is_strict_and_complete(tmp_path: Path) -> None:
    build_workspace(tmp_path)

    result = run_cli(
        "query",
        "缓存分层如何工作",
        "--workspace",
        str(tmp_path),
        "--mock",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert list(payload) == ["answer", "trace"]
    assert payload["answer"]
    trace = payload["trace"]
    assert trace["schema"] == "wikimem.query_trace"
    assert trace["trace_version"] == 1
    assert trace["mode"] == "mock"
    assert trace["zero_hop"] is False and trace["hop"] == 1
    assert isinstance(trace["tool_calls"], dict)
    assert set(trace["tool_calls"]) == {
        "total",
        "prefetch_candidates",
        "read_wiki_pages",
        "read_raw_source",
    }
    assert trace["ppr_ranking"] and len(trace["ppr_ranking"]) == 4
    assert trace["decision_sha256"]
    assert (tmp_path / TRACE_FILE).is_file()


def test_query_no_trace_writes_nothing(tmp_path: Path) -> None:
    build_workspace(tmp_path)

    result = run_cli(
        "query",
        "缓存",
        "--workspace",
        str(tmp_path),
        "--mock",
        "--json",
        "--no-trace",
        cwd=tmp_path,
    )

    assert result.returncode == 0
    assert not (tmp_path / TRACE_FILE).exists()


def test_query_human_output_lists_stages_in_order(tmp_path: Path) -> None:
    build_workspace(tmp_path)

    result = run_cli(
        "query",
        "缓存分层如何工作",
        "--workspace",
        str(tmp_path),
        "--mock",
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    output = result.stdout
    assert output.startswith("WikiMem query · mock=true")
    assert output.index("query:") < output.index("seeds bm25:")
    assert output.index("seeds bm25:") < output.index("seeds rrf:")
    assert output.index("seeds rrf:") < output.index("cards:")
    assert output.index("cards:") < output.index("listwise:")
    assert output.index("listwise:") < output.index("reads:")
    assert output.index("reads:") < output.index("citation:")
    assert output.index("citation:") < output.index("answer:")
    assert output.rstrip().endswith("read_rounds=1")


def test_query_missing_or_extra_positional_exits_two(tmp_path: Path) -> None:
    missing = run_cli("query", "--mock", "--json", cwd=tmp_path)
    assert missing.returncode == 2
    assert json.loads(missing.stdout)["error"]["code"] == "invalid_input"

    extra = run_cli("query", "a", "b", "--mock", "--json", cwd=tmp_path)
    assert extra.returncode == 2


def test_query_empty_string_is_legal(tmp_path: Path) -> None:
    build_workspace(tmp_path)

    result = run_cli(
        "query", "", "--workspace", str(tmp_path), "--mock", "--json", cwd=tmp_path
    )

    assert result.returncode == 0
    trace = json.loads(result.stdout)["trace"]
    assert trace["seed_recall"]["fallback"] == "no_seeds"


def test_query_stale_metrics_exits_three_with_hint(tmp_path: Path) -> None:
    build_workspace(tmp_path)
    (tmp_path / ".wikimem" / "graph_metrics.json").unlink()

    result = run_cli(
        "query", "缓存", "--workspace", str(tmp_path), "--mock", "--json", cwd=tmp_path
    )

    assert result.returncode == 3
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "stale_index"
    assert "wikimem index" in error["hint"]


def test_strict_exit_one_on_unread_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from wikimem import agent, cli
    from wikimem.models import QueryResult, TraceEvent

    trace = TraceEvent(
        query="q",
        citation={"cited": ["ghost"], "unread": ["ghost"], "unknown": ["ghost"]},
    )
    monkeypatch.setattr(
        agent,
        "run_query",
        lambda **kwargs: QueryResult(answer="[[ghost]]", trace=trace),
    )

    assert (
        cli.main(
            ["query", "q", "--mock", "--strict", "--json", "--workspace", str(tmp_path)]
        )
        == 1
    )

    captured = capsys.readouterr()
    assert json.loads(captured.out)["answer"] == "[[ghost]]"


def test_strict_exit_one_on_forced_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from wikimem import agent, cli
    from wikimem.models import QueryResult, TraceEvent

    trace = TraceEvent(query="q", status="forced", forced_reason="budget")
    monkeypatch.setattr(
        agent, "run_query", lambda **kwargs: QueryResult(answer="x", trace=trace)
    )

    assert (
        cli.main(["query", "q", "--mock", "--strict", "--workspace", str(tmp_path)]) == 1
    )
    capsys.readouterr()


def test_forced_status_is_exit_zero_without_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from wikimem import agent, cli
    from wikimem.models import QueryResult, TraceEvent

    trace = TraceEvent(query="q", status="forced", forced_reason="budget")
    monkeypatch.setattr(
        agent, "run_query", lambda **kwargs: QueryResult(answer="x", trace=trace)
    )

    assert cli.main(["query", "q", "--mock", "--workspace", str(tmp_path)]) == 0
    capsys.readouterr()
