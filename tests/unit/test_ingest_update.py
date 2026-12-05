"""Ingest update/recompile path (ticket T8, spec sections 7.2/7.3/7.5)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from wikimem import cli, compiler
from wikimem.compiler import (
    _merge_sources,
    _render_content_update,
    _render_page_text,
    _split_page_text,
    run_ingest,
)
from wikimem.errors import InputError, InternalError
from wikimem.graph_engine import compute_graph_metrics, scan_wiki, write_graph_metrics
from wikimem.models import ROLE_CORE, ROLE_MOC, Config

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "seed_demo_wiki.py"

RAW_PATH = "raw/缓存一致性协议.md"
RAW_TEXT = (
    "# 缓存一致性协议\n"
    "\n"
    "缓存一致性协议保证多个缓存副本之间的一致性。常见协议包括 MESI 与目录协议。\n"
    "\n"
    "## 要点\n"
    "- MESI 使用四种状态：Modified、Exclusive、Shared、Invalid。\n"
    "- 目录协议在大规模多核系统中减少广播开销。\n"
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def write_page(
    workspace: Path,
    name: str,
    *,
    page_id: str,
    title: str,
    summary: str,
    body: str,
    sources: list[dict[str, Any]] | None = None,
    generator: str | None = "mock-v1",
    updated_at: str | None = "2026-12-04",
) -> Path:
    mapping: dict[str, Any] = {"id": page_id, "title": title, "summary": summary}
    if sources is not None:
        mapping["sources"] = sources
    if updated_at is not None:
        mapping["updated_at"] = updated_at
    if generator is not None:
        mapping["generator"] = generator
    wiki = workspace / "wiki"
    wiki.mkdir(parents=True, exist_ok=True)
    path = wiki / name
    path.write_text(_render_page_text(mapping, body), encoding="utf-8")
    return path


def write_raw(workspace: Path, name: str, text: str) -> Path:
    path = workspace / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def run_cli(
    *arguments: str, cwd: Path, env_extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name in ("WIKIMEM_MOCK", "OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME"):
        env.pop(name, None)
    env["PYTHONHASHSEED"] = "0"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "wikimem", *arguments],
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def force_roles(workspace: Path, *, moc: set[str], core: set[str]) -> None:
    """Persist valid metrics whose ``node_role`` maps the given overrides."""

    scan = scan_wiki(workspace)
    metrics, _ = compute_graph_metrics(
        scan.pages,
        scan.edges,
        wiki_state_hash=scan.wiki_state_hash,
        content_digest=scan.content_digest,
    )
    for page_id in moc:
        metrics.node_role[page_id] = ROLE_MOC
    for page_id in core:
        metrics.node_role[page_id] = ROLE_CORE
    write_graph_metrics(workspace, metrics)


def seed_demo(workspace: Path) -> None:
    env = os.environ.copy()
    for name in ("WIKIMEM_MOCK", "OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME"):
        env.pop(name, None)
    env["PYTHONHASHSEED"] = "0"
    env["WIKIMEM_NOW"] = "2026-12-05"
    seeded = subprocess.run(
        [sys.executable, str(GENERATOR), "--workspace", str(workspace)],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert seeded.returncode == 0, seeded.stderr
    indexed = subprocess.run(
        [sys.executable, "-m", "wikimem", "index", "--mock", "--json"],
        cwd=str(workspace),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert indexed.returncode == 0, indexed.stderr


def owner_metrics(
    workspace: Path, raw_path: str
) -> tuple[list[str], dict[str, str], dict[str, float]]:
    scan = scan_wiki(workspace)
    owners = sorted(
        page.id
        for page in scan.pages
        if any(source.path == raw_path for source in page.sources)
    )
    data = json.loads(
        (workspace / ".wikimem" / "graph_metrics.json").read_text(encoding="utf-8")
    )
    return owners, data["node_role"], data["pagerank"]


# ---------------------------------------------------------------------------
# single owner: written then idempotent
# ---------------------------------------------------------------------------


def test_single_owner_update_then_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_raw(tmp_path, "缓存一致性协议.md", RAW_TEXT)
    page_path = write_page(
        tmp_path,
        "缓存一致性协议.md",
        page_id="缓存一致性协议",
        title="缓存一致性协议",
        summary="旧摘要",
        body="旧正文。",
        sources=[{"path": RAW_PATH, "sha256": "f" * 64}],
    )
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05T00:00:00Z")

    first = run_ingest(workspace=tmp_path, config=Config(mock=True), raw_file=RAW_PATH)
    assert first.status == "written"
    assert first.created == []
    assert first.updated == ["缓存一致性协议"]
    assert first.pending == []
    assert first.cache_status == "fresh"
    assert first.llm_calls == 0
    assert first.wiki_state_after != first.wiki_state_before

    mapping, body = _split_page_text(page_path.read_text(encoding="utf-8"))
    assert mapping["id"] == "缓存一致性协议"
    assert mapping["title"] == "缓存一致性协议"
    assert mapping["sources"][0]["sha256"] == first.raw_sha256
    assert mapping["updated_at"] == "2026-12-05"
    assert body.startswith("# 缓存一致性协议")
    assert "## 要点" in body
    assert not list(tmp_path.rglob(".*.tmp"))

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("unchanged ingest must not write, prefetch, or embed")

    before = snapshot(tmp_path)
    monkeypatch.setattr(compiler, "_atomic_write", forbidden)
    monkeypatch.setattr(compiler, "prefetch_candidates", forbidden)
    monkeypatch.setattr(compiler, "build_mock_embeddings", forbidden)
    monkeypatch.setattr(compiler, "write_graph_metrics", forbidden)

    second = run_ingest(workspace=tmp_path, config=Config(mock=True), raw_file=RAW_PATH)
    assert second.status == "unchanged"
    assert second.created == []
    assert second.updated == []
    assert second.pending == []
    assert second.unchanged == ["缓存一致性协议"]
    assert second.cache_status == "fresh"
    assert second.llm_calls == 0
    assert second.wiki_state_after == second.wiki_state_before == first.wiki_state_after
    assert snapshot(tmp_path) == before


# ---------------------------------------------------------------------------
# updated_at semantics
# ---------------------------------------------------------------------------


def test_updated_at_uses_wikimem_now_and_keeps_max(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = write_raw(tmp_path, "缓存一致性协议.md", RAW_TEXT)
    page_path = write_page(
        tmp_path,
        "缓存一致性协议.md",
        page_id="缓存一致性协议",
        title="缓存一致性协议",
        summary="旧摘要",
        body="旧正文。",
        sources=[{"path": RAW_PATH, "sha256": "f" * 64}],
    )

    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05")
    first = run_ingest(workspace=tmp_path, config=Config(mock=True), raw_file=RAW_PATH)
    assert first.status == "written"
    mapping, _ = _split_page_text(page_path.read_text(encoding="utf-8"))
    assert mapping["updated_at"] == "2026-12-05"

    raw.write_text(RAW_TEXT + "\n追加一段。\n", encoding="utf-8")
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-01")
    second = run_ingest(workspace=tmp_path, config=Config(mock=True), raw_file=RAW_PATH)
    assert second.status == "written"
    assert second.updated == ["缓存一致性协议"]
    mapping, _ = _split_page_text(page_path.read_text(encoding="utf-8"))
    assert mapping["updated_at"] == "2026-12-05"
    assert mapping["sources"][0]["sha256"] == second.raw_sha256


def test_invalid_wikimem_now_exits_two_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_raw(tmp_path, "缓存一致性协议.md", RAW_TEXT)
    page_path = write_page(
        tmp_path,
        "缓存一致性协议.md",
        page_id="缓存一致性协议",
        title="缓存一致性协议",
        summary="旧摘要",
        body="旧正文。",
        sources=[{"path": RAW_PATH, "sha256": "f" * 64}],
    )
    before = page_path.read_bytes()
    monkeypatch.setenv("WIKIMEM_NOW", "05/12/2026")

    with pytest.raises(InputError) as error:
        run_ingest(workspace=tmp_path, config=Config(mock=True), raw_file=RAW_PATH)
    assert error.value.code == "invalid_input"
    assert page_path.read_bytes() == before

    result = run_cli("ingest", RAW_PATH, "--mock", "--json", cwd=tmp_path)
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["command"] == "ingest"
    assert payload["error"]["code"] == "invalid_input"
    assert page_path.read_bytes() == before


def test_render_content_update_leaves_identical_bytes_alone(tmp_path: Path) -> None:
    page_path = write_page(
        tmp_path,
        "p.md",
        page_id="p",
        title="P",
        summary="摘要",
        body="正文。",
        sources=[{"path": "raw/x.md", "sha256": "a" * 64}],
    )
    page = scan_wiki(tmp_path).pages[0]
    text = page_path.read_text(encoding="utf-8")

    rendered = _render_content_update(
        tmp_path,
        page,
        {},
        page.body,
        "2099-01-01",
        raw_path="raw/x.md",
        raw_sha256="a" * 64,
    )
    assert rendered is None

    changed = _render_content_update(
        tmp_path,
        page,
        {"summary": "新摘要"},
        page.body,
        "2026-12-05",
        raw_path="raw/x.md",
        raw_sha256="b" * 64,
    )
    assert changed is not None and changed != text
    mapping, body = _split_page_text(changed)
    assert mapping["summary"] == "新摘要"
    assert mapping["updated_at"] == "2026-12-05"
    assert mapping["sources"] == [{"path": "raw/x.md", "sha256": "b" * 64}]
    assert body.strip("\n") == "正文。"


def test_merge_sources_keeps_old_anchors_and_updates_hash() -> None:
    merged = _merge_sources(
        [
            {"path": "raw/x.md", "sha256": "a" * 64, "lines": "L1-L2"},
            {"path": "raw/y.md", "sha256": "b" * 64, "lines": "L3"},
        ],
        "raw/x.md",
        "c" * 64,
    )
    assert merged == [
        {"path": "raw/x.md", "sha256": "c" * 64, "lines": "L1-L2"},
        {"path": "raw/y.md", "sha256": "b" * 64, "lines": "L3"},
    ]
    assert _merge_sources([], "raw/x.md", "d" * 64) == [
        {"path": "raw/x.md", "sha256": "d" * 64}
    ]


# ---------------------------------------------------------------------------
# multiple owners: two content writes per run, remainder pending
# ---------------------------------------------------------------------------


def test_demo_design_multi_owner_updates_two_then_drains(tmp_path: Path) -> None:
    seed_demo(tmp_path)
    owners, roles, pagerank = owner_metrics(tmp_path, "raw/design.md")
    assert len(owners) == 5
    content = sorted(
        (page_id for page_id in owners if roles[page_id] != ROLE_MOC),
        key=lambda page_id: (-pagerank[page_id], page_id),
    )
    assert len(content) == 2

    titles = {
        page_id: _split_page_text(
            (tmp_path / "wiki" / f"{page_id}.md").read_text(encoding="utf-8")
        )[0]["title"]
        for page_id in owners
    }
    raw = tmp_path / "raw" / "design.md"
    raw.write_text(
        raw.read_text(encoding="utf-8") + "\n新增段落：补充说明。\n", encoding="utf-8"
    )

    runs: list[dict[str, Any]] = []
    env = {"WIKIMEM_NOW": "2026-12-05"}
    while True:
        result = run_cli(
            "ingest", "raw/design.md", "--mock", "--json", cwd=tmp_path, env_extra=env
        )
        payload = json.loads(result.stdout)
        runs.append(payload)
        assert payload["cache_status"] == "fresh"
        assert payload["llm_calls"] == 0
        assert len(payload["updated"]) <= 2
        assert result.returncode == (1 if payload["pending"] else 0), result.stderr
        assert result.stderr == ""
        if payload["status"] == "unchanged":
            assert payload["created"] == []
            assert payload["updated"] == []
            assert payload["pending"] == []
            break
        assert len(runs) <= 5

    first = runs[0]
    assert first["status"] == "partial"
    assert sorted(first["updated"]) == sorted(content[:2])
    assert first["pending"]
    assert set(first["updated"]).isdisjoint(first["pending"])
    for page_id in first["updated"]:
        mapping, body = _split_page_text(
            (tmp_path / "wiki" / f"{page_id}.md").read_text(encoding="utf-8")
        )
        assert mapping["title"] == titles[page_id]
        assert mapping["updated_at"] == "2026-12-05"
        assert mapping["sources"][0]["sha256"] == first["raw_sha256"]
        assert body.startswith(f"# {titles[page_id]}")

    touched = set()
    for payload in runs:
        touched.update(payload["updated"])
        touched.update(payload["moc_updated"])
    assert touched == set(owners)

    final_sha = runs[-1]["raw_sha256"]
    for page_id in owners:
        mapping, _ = _split_page_text(
            (tmp_path / "wiki" / f"{page_id}.md").read_text(encoding="utf-8")
        )
        assert mapping["sources"][0]["sha256"] == final_sha

    before = snapshot(tmp_path)
    repeat = run_cli(
        "ingest", "raw/design.md", "--mock", "--json", cwd=tmp_path, env_extra=env
    )
    assert repeat.returncode == 0
    assert json.loads(repeat.stdout)["status"] == "unchanged"
    assert snapshot(tmp_path) == before


def test_cli_human_reports_partial_and_pending(tmp_path: Path) -> None:
    seed_demo(tmp_path)
    raw = tmp_path / "raw" / "design.md"
    raw.write_text(raw.read_text(encoding="utf-8") + "\n补充。\n", encoding="utf-8")

    first = run_cli(
        "ingest",
        "raw/design.md",
        "--mock",
        cwd=tmp_path,
        env_extra={"WIKIMEM_NOW": "2026-12-05"},
    )
    assert first.returncode == 1
    assert first.stderr == ""
    assert first.stdout.startswith("WikiMem ingest · status=partial")
    assert "pending: " in first.stdout
    assert "cache: fresh" in first.stdout


# ---------------------------------------------------------------------------
# ineligible owners stay pending without being overwritten
# ---------------------------------------------------------------------------


def test_manual_and_multisource_owners_pend_unchanged(tmp_path: Path) -> None:
    write_raw(tmp_path, "缓存一致性协议.md", RAW_TEXT)
    write_raw(tmp_path, "other.md", "另一个来源。\n")
    manual = write_page(
        tmp_path,
        "manual.md",
        page_id="manual",
        title="人工页",
        summary="人工维护。",
        body="人工正文。",
        sources=[{"path": RAW_PATH, "sha256": "f" * 64}],
        generator="human",
    )
    multi = write_page(
        tmp_path,
        "multi.md",
        page_id="multi",
        title="多源页",
        summary="两个来源。",
        body="多源正文。",
        sources=[
            {"path": RAW_PATH, "sha256": "f" * 64},
            {"path": "raw/other.md", "sha256": "e" * 64},
        ],
    )
    write_page(
        tmp_path,
        "friend.md",
        page_id="friend",
        title="关联页",
        summary="关联。",
        body="见 [[manual]] 与 [[multi]]。",
    )
    before = {manual: manual.read_bytes(), multi: multi.read_bytes()}

    report = run_ingest(workspace=tmp_path, config=Config(mock=True), raw_file=RAW_PATH)
    assert report.status == "partial"
    assert report.updated == []
    assert report.created == []
    assert report.pending == ["manual", "multi"]
    assert report.llm_calls == 0
    assert manual.read_bytes() == before[manual]
    assert multi.read_bytes() == before[multi]

    cli_result = run_cli("ingest", RAW_PATH, "--mock", "--json", cwd=tmp_path)
    assert cli_result.returncode == 1
    assert json.loads(cli_result.stdout)["pending"] == ["manual", "multi"]


# ---------------------------------------------------------------------------
# MOC owners: provenance only, link append/skip
# ---------------------------------------------------------------------------


def test_moc_owner_provenance_only_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05")
    write_raw(tmp_path, "缓存一致性协议.md", RAW_TEXT)
    moc_path = write_page(
        tmp_path,
        "moc.md",
        page_id="moc",
        title="目录页",
        summary="导航。",
        body="目录正文，见 [[a]]。",
        sources=[{"path": RAW_PATH, "sha256": "f" * 64}],
    )
    write_page(
        tmp_path,
        "a.md",
        page_id="a",
        title="页面 A",
        summary="A。",
        body="A 正文。",
    )
    force_roles(tmp_path, moc={"moc"}, core={"a"})
    body_before = _split_page_text(moc_path.read_text(encoding="utf-8"))[1]

    report = run_ingest(workspace=tmp_path, config=Config(mock=True), raw_file=RAW_PATH)
    assert report.status == "written"
    assert report.moc_updated == ["moc"]
    assert report.updated == []
    assert report.pending == []
    mapping, body = _split_page_text(moc_path.read_text(encoding="utf-8"))
    assert mapping["sources"][0]["sha256"] == report.raw_sha256
    assert (
        mapping["updated_at"] == "2026-12-04" or mapping["updated_at"] >= "2026-12-04"
    )
    assert body == body_before


def test_moc_append_adds_link_and_skips_when_present(tmp_path: Path) -> None:
    write_raw(tmp_path, "目标页.md", "# 目标页\n\n目标正文更新。\n")
    write_page(
        tmp_path,
        "target.md",
        page_id="target",
        title="目标页",
        summary="目标摘要。",
        body="目标正文，见 [[a]]。",
        sources=[{"path": "raw/目标页.md", "sha256": "f" * 64}],
    )
    write_page(
        tmp_path,
        "a.md",
        page_id="a",
        title="页面 A",
        summary="A。",
        body="见 [[target]]。",
    )
    moc_path = write_page(
        tmp_path,
        "moc.md",
        page_id="moc",
        title="目录页",
        summary="导航。",
        body="目录正文。",
    )
    force_roles(tmp_path, moc={"moc"}, core={"target", "a"})

    report = run_ingest(
        workspace=tmp_path, config=Config(mock=True), raw_file="raw/目标页.md"
    )
    assert report.updated == ["target"]
    assert report.moc_updated == ["moc"]
    moc_body = _split_page_text(moc_path.read_text(encoding="utf-8"))[1]
    assert "## 相关页面" in moc_body
    assert "- [[target]] — " in moc_body

    # A MOC that already links the updated page is left byte-identical.
    blocking = write_page(
        tmp_path,
        "blocking.md",
        page_id="blocking",
        title="目录页二",
        summary="导航二。",
        body="目录二，见 [[target]]。",
    )
    force_roles(tmp_path, moc={"blocking"}, core={"target", "a"})
    before = blocking.read_bytes()
    (tmp_path / "raw" / "目标页.md").write_text(
        "# 目标页\n\n目标正文再次更新。\n", encoding="utf-8"
    )
    second = run_ingest(
        workspace=tmp_path, config=Config(mock=True), raw_file="raw/目标页.md"
    )
    assert second.status == "written"
    assert second.updated == ["target"]
    assert "blocking" not in second.moc_updated
    assert blocking.read_bytes() == before


# ---------------------------------------------------------------------------
# cache write failure
# ---------------------------------------------------------------------------


def test_cache_write_failure_cli_stale_exit_one_keeps_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_raw(tmp_path, "缓存一致性协议.md", RAW_TEXT)
    page_path = write_page(
        tmp_path,
        "缓存一致性协议.md",
        page_id="缓存一致性协议",
        title="缓存一致性协议",
        summary="旧摘要",
        body="旧正文。",
        sources=[{"path": RAW_PATH, "sha256": "f" * 64}],
    )
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05")

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise InternalError("cache write failed", code="write_failed")

    monkeypatch.setattr(compiler, "write_graph_metrics", fail)
    code = cli.main(
        ["ingest", RAW_PATH, "--mock", "--json", "--workspace", str(tmp_path)]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["status"] == "written"
    assert payload["updated"] == ["缓存一致性协议"]
    assert payload["cache_status"] == "stale"
    mapping, _ = _split_page_text(page_path.read_text(encoding="utf-8"))
    assert mapping["sources"][0]["sha256"] == payload["raw_sha256"]
