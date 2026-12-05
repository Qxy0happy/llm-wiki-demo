from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wikimem import compiler
from wikimem.compiler import (
    _decode_ingest_raw,
    _insert_moc_entry,
    _load_ingest_raw,
    _moc_entry,
    _mock_extract,
    _ordered_frontmatter,
    _render_page_text,
    _resolve_slug,
    _slugify,
    _split_page_text,
    run_ingest,
)
from wikimem.config import load_config
from wikimem.errors import (
    DataError,
    InputError,
    InternalError,
    LLMError,
    MissingCredentialError,
)
from wikimem.llm import ChatResult, PromptCacheMetadata
from wikimem.models import Config

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "seed_demo_wiki.py"

DEMO_RAW_PATH = "raw/缓存一致性协议.md"
DEMO_RAW = (
    "# 缓存一致性协议\n"
    "\n"
    "缓存一致性协议保证多个缓存副本之间的一致性。常见协议包括 MESI 与目录协议。\n"
    "\n"
    "## 要点\n"
    "- MESI 使用四种状态：Modified、Exclusive、Shared、Invalid。\n"
    "- 目录协议在大规模多核系统中减少广播开销。\n"
)
DEMO_RAW_SHA = "cbf99b617257bb3dd62c7fc248066c77ea7acffa14277a8e87eda7b07cfc4073"

REPORT_KEYS = [
    "schema_version",
    "command",
    "status",
    "raw_path",
    "raw_sha256",
    "wiki_state_before",
    "wiki_state_after",
    "created",
    "updated",
    "unchanged",
    "moc_updated",
    "pending",
    "removed_links",
    "repaired_anchors",
    "warnings",
    "cache_status",
    "llm_calls",
]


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
    generator: str = "mock-v1",
) -> None:
    mapping: dict[str, Any] = {
        "id": page_id,
        "title": title,
        "summary": summary,
    }
    if sources is not None:
        mapping["sources"] = sources
    mapping["updated_at"] = "2026-12-04"
    mapping["generator"] = generator
    text = _render_page_text(mapping, body)
    wiki = workspace / "wiki"
    wiki.mkdir(parents=True, exist_ok=True)
    (wiki / name).write_text(text, encoding="utf-8")


def seed_pages(workspace: Path) -> None:
    write_page(
        workspace,
        "cache.md",
        page_id="cache",
        title="缓存分层",
        summary="缓存分层与命中策略。",
        body="缓存分层说明，见 [[ppr]]。",
    )
    write_page(
        workspace,
        "ppr.md",
        page_id="ppr",
        title="PPR 扩散",
        summary="图扩散与候选召回。",
        body="PPR 在双向图上扩散，见 [[cache]]。",
    )
    write_page(
        workspace,
        "moc.md",
        page_id="moc",
        title="知识库目录",
        summary="导航入口。",
        body="目录页，见 [[cache]] 与 [[ppr]]。",
    )


def write_raw(workspace: Path, name: str, text: str) -> Path:
    path = workspace / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def run_cli(
    *arguments: str,
    cwd: Path,
    env_extra: dict[str, str] | None = None,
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


# ---------------------------------------------------------------------------
# slug (section 7.3)
# ---------------------------------------------------------------------------


def test_slugify_normalises_case_space_and_symbols() -> None:
    assert _slugify("缓存 一致性 协议") == "缓存-一致性-协议"
    assert _slugify("Hello_World!!") == "hello-world"
    assert _slugify("Ａ Ｂ") == "a-b"
    assert _slugify("  --Already--  ") == "already"


def test_slugify_empty_and_truncated() -> None:
    digest = hashlib.sha256(b"!!!").hexdigest()[:8]
    assert _slugify("!!!") == f"page-{digest}"
    assert _slugify("x" * 80) == "x" * 64
    assert not _slugify("a" * 63 + "-b").endswith("-")
    assert len(_slugify("a" * 63 + "-b")) == 63


def test_resolve_slug_conflicts_and_exhaustion(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    raw_sha = "0" * 64

    (wiki / "a.md").write_text("x", encoding="utf-8")
    assert _resolve_slug(tmp_path, "a", raw_sha, {"a"}) == "a-2"

    (wiki / "a-2.md").write_text("x", encoding="utf-8")
    assert _resolve_slug(tmp_path, "a", raw_sha, {"a"}) == "a-3"

    for number in range(2, 102):
        (wiki / f"a-{number}.md").write_text("x", encoding="utf-8")
    digest = hashlib.sha256(("a\0" + raw_sha).encode("utf-8")).hexdigest()[:8]
    fallback = f"a-{digest}"
    assert _resolve_slug(tmp_path, "a", raw_sha, {"a"}) == fallback

    (wiki / f"{fallback}.md").write_text("x", encoding="utf-8")
    with pytest.raises(DataError) as error:
        _resolve_slug(tmp_path, "a", raw_sha, {"a"})
    assert error.value.code == "slug_exhausted"


# ---------------------------------------------------------------------------
# N1 / raw validation (sections 2.3 and 7.1)
# ---------------------------------------------------------------------------


def test_n1_strips_bom_and_normalises_newlines() -> None:
    text = _decode_ingest_raw(b"\xef\xbb\xbfa\r\nb\rc")
    assert text == "a\nb\nc"
    assert (
        hashlib.sha256(text.encode("utf-8")).hexdigest()
        == hashlib.sha256(b"a\nb\nc").hexdigest()
    )


def test_n1_rejects_invalid_encoding() -> None:
    with pytest.raises(InputError) as error:
        _decode_ingest_raw(b"\xff")
    assert error.value.code == "invalid_encoding"


def test_load_raw_hash_is_line_ending_independent(tmp_path: Path) -> None:
    crlf = write_raw(tmp_path, "a.md", "line1\r\nline2\r\n")
    lf = write_raw(tmp_path, "b.md", "line1\nline2\n")
    first_path, first_text, first_sha = _load_ingest_raw(tmp_path, str(crlf))
    second_path, second_text, second_sha = _load_ingest_raw(tmp_path, str(lf))
    assert first_path == "raw/a.md"
    assert second_path == "raw/b.md"
    assert first_text == second_text == "line1\nline2\n"
    assert first_sha == second_sha


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("directory", "is_directory"),
        ("outside", "raw_not_found"),
        ("missing", "raw_not_found"),
        ("unsupported", "unsupported_raw_type"),
        ("invalid_encoding", "invalid_encoding"),
        ("not_text", "not_text"),
        ("empty", "empty_raw"),
        ("n1_too_large", "raw_too_large"),
        ("file_too_large", "raw_too_large"),
    ],
)
def test_ingest_input_errors_write_nothing(
    tmp_path: Path, case: str, code: str
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    target: str
    if case == "directory":
        (raw / "dir.md").mkdir()
        target = "raw/dir.md"
    elif case == "outside":
        (tmp_path / "secret.md").write_text("x", encoding="utf-8")
        target = str(tmp_path / "secret.md")
    elif case == "missing":
        target = "raw/missing.md"
    elif case == "unsupported":
        (raw / "note.csv").write_text("x", encoding="utf-8")
        target = "raw/note.csv"
    elif case == "invalid_encoding":
        (raw / "bad.md").write_bytes(b"\xff\xfe")
        target = "raw/bad.md"
    elif case == "not_text":
        (raw / "nul.md").write_bytes(b"abc\x00def")
        target = "raw/nul.md"
    elif case == "empty":
        (raw / "empty.md").write_text(" \n\t\n", encoding="utf-8")
        target = "raw/empty.md"
    elif case == "n1_too_large":
        (raw / "big.md").write_text("a" * 32769, encoding="utf-8")
        target = "raw/big.md"
    else:
        (raw / "huge.md").write_text("a" * (1024 * 1024 + 1), encoding="utf-8")
        target = "raw/huge.md"

    with pytest.raises(InputError) as error:
        run_ingest(workspace=tmp_path, config=Config(mock=True), raw_file=target)
    assert error.value.code == code
    assert not (tmp_path / "wiki").exists()


# ---------------------------------------------------------------------------
# mock extraction and frontmatter (sections 7.3/7.4)
# ---------------------------------------------------------------------------


def test_mock_extract_demo_raw() -> None:
    title, summary, points = _mock_extract(DEMO_RAW, "缓存一致性协议")
    assert title == "缓存一致性协议"
    assert summary == (
        "缓存一致性协议保证多个缓存副本之间的一致性。 常见协议包括 MESI 与目录协议。"
    )
    assert len(summary) <= 60
    assert points == [
        "MESI 使用四种状态：Modified、Exclusive、Shared、Invalid。",
        "目录协议在大规模多核系统中减少广播开销。",
    ]


def test_mock_extract_title_fallback_and_summary_clip() -> None:
    title, summary, points = _mock_extract("just prose\n", "stem-name")
    assert title == "stem-name"
    assert summary == "just prose"
    assert points == ["just prose"]

    long_text = "# T\n\n" + "字" * 80 + "。\n"
    title, summary, _ = _mock_extract(long_text, "t")
    assert title == "T"
    assert len(summary) == 60
    assert summary.endswith("…")


def test_frontmatter_key_order_and_whole_file_source() -> None:
    mapping = {
        "generator": "mock-v1",
        "summary": "s",
        "sources": [{"path": "raw/a.md", "sha256": "0" * 64}],
        "id": "x",
        "title": "t",
        "zeta": 1,
        "alpha": 2,
    }
    assert list(_ordered_frontmatter(mapping)) == [
        "id",
        "title",
        "summary",
        "sources",
        "generator",
        "alpha",
        "zeta",
    ]
    text = _render_page_text(mapping, "# t")
    assert "lines" not in text
    assert text.endswith("\n") and not text.endswith("\n\n")
    parsed, body = _split_page_text(text)
    assert list(parsed) == [
        "id",
        "title",
        "summary",
        "sources",
        "generator",
        "alpha",
        "zeta",
    ]
    assert parsed["sources"] == [{"path": "raw/a.md", "sha256": "0" * 64}]
    assert body.strip("\n") == "# t"


# ---------------------------------------------------------------------------
# new-page ingest and idempotency (sections 7.4/7.5)
# ---------------------------------------------------------------------------


def test_ingest_creates_page_then_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_pages(tmp_path)
    write_raw(tmp_path, "缓存一致性协议.md", DEMO_RAW)
    config = Config(mock=True)
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05")

    first = run_ingest(workspace=tmp_path, config=config, raw_file=DEMO_RAW_PATH)
    assert list(first.to_dict()) == REPORT_KEYS
    assert first.status == "written"
    assert first.created == ["缓存一致性协议"]
    assert first.updated == []
    assert first.pending == []
    assert first.raw_sha256 == DEMO_RAW_SHA
    assert first.cache_status == "fresh"
    assert first.llm_calls == 0
    assert first.wiki_state_after != first.wiki_state_before

    page_path = tmp_path / "wiki" / "缓存一致性协议.md"
    page_text = page_path.read_text(encoding="utf-8")
    mapping, body = _split_page_text(page_text)
    assert mapping["id"] == "缓存一致性协议"
    assert mapping["generator"] == "mock-v1"
    assert mapping["updated_at"] == "2026-12-05"
    assert mapping["sources"] == [{"path": DEMO_RAW_PATH, "sha256": DEMO_RAW_SHA}]
    assert body.startswith("# 缓存一致性协议")
    assert "## 要点" in body
    assert "- MESI 使用四种状态" in body
    assert "## 溯源" in body and f"- {DEMO_RAW_PATH}" in body
    assert not list(tmp_path.rglob(".*.tmp"))

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("unchanged ingest must not write or prefetch")

    snapshot_before = snapshot(tmp_path)
    monkeypatch.setattr(compiler, "_atomic_write", forbidden)
    monkeypatch.setattr(compiler, "build_mock_embeddings", forbidden)
    monkeypatch.setattr(compiler, "write_graph_metrics", forbidden)
    monkeypatch.setattr(compiler, "prefetch_candidates", forbidden)

    second = run_ingest(workspace=tmp_path, config=config, raw_file=DEMO_RAW_PATH)
    assert second.status == "unchanged"
    assert second.created == []
    assert second.updated == []
    assert second.pending == []
    assert second.unchanged == ["缓存一致性协议"]
    assert second.llm_calls == 0
    assert second.cache_status == "fresh"
    assert second.wiki_state_after == second.wiki_state_before == first.wiki_state_after
    assert snapshot(tmp_path) == snapshot_before

    edited = page_text + "\n人工备注\n"
    page_path.write_text(edited, encoding="utf-8")
    snapshot_before = snapshot(tmp_path)
    third = run_ingest(workspace=tmp_path, config=config, raw_file=DEMO_RAW_PATH)
    assert third.status == "unchanged"
    assert third.llm_calls == 0
    assert third.wiki_state_after == third.wiki_state_before
    assert snapshot(tmp_path) == snapshot_before
    assert "人工备注" in page_path.read_text(encoding="utf-8")


def test_ingest_owner_update_regenerates_mock_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "wiki").mkdir()
    raw = write_raw(tmp_path, "缓存一致性协议.md", DEMO_RAW)
    write_page(
        tmp_path,
        "缓存一致性协议.md",
        page_id="缓存一致性协议",
        title="缓存一致性协议",
        summary="旧摘要",
        body="旧正文。",
        sources=[{"path": DEMO_RAW_PATH, "sha256": "f" * 64}],
    )
    for name in ("a", "b"):
        write_page(
            tmp_path,
            f"{name}.md",
            page_id=name,
            title=f"链接 {name}",
            summary="指向目标页。",
            body="目标见 [[缓存一致性协议]]。",
        )
    config = Config(mock=True)
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05")
    first = run_ingest(workspace=tmp_path, config=config, raw_file=DEMO_RAW_PATH)
    assert first.status == "written"
    assert first.created == []
    assert first.updated == ["缓存一致性协议"]

    raw.write_text(
        DEMO_RAW.replace("MESI 与目录协议", "MESI 与目录协议，以及 MOESI"),
        encoding="utf-8",
    )
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-06")
    second = run_ingest(workspace=tmp_path, config=config, raw_file=DEMO_RAW_PATH)
    assert second.status == "written"
    assert second.created == []
    assert second.updated == ["缓存一致性协议"]
    assert second.pending == []
    assert second.cache_status == "fresh"
    mapping, _ = _split_page_text(
        (tmp_path / "wiki" / "缓存一致性协议.md").read_text(encoding="utf-8")
    )
    assert mapping["id"] == "缓存一致性协议"
    assert mapping["updated_at"] == "2026-12-06"
    assert mapping["sources"][0]["sha256"] == second.raw_sha256


def test_ingest_exact_title_merge_without_mock_source_pends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "wiki").mkdir()
    write_raw(tmp_path, "other.md", "another source\n")
    write_page(
        tmp_path,
        "other.md",
        page_id="other",
        title="缓存一致性协议",
        summary="旧摘要",
        body="旧正文。",
        sources=[{"path": "raw/other.md", "sha256": "1" * 64}],
    )
    write_raw(tmp_path, "缓存一致性协议.md", DEMO_RAW)
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05")

    report = run_ingest(
        workspace=tmp_path, config=Config(mock=True), raw_file=DEMO_RAW_PATH
    )
    assert report.status == "partial"
    assert report.created == []
    assert report.updated == []
    assert report.pending == ["other"]
    assert not (tmp_path / "wiki" / "缓存一致性协议.md").exists()


def test_cache_write_failure_keeps_page_and_reports_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_pages(tmp_path)
    write_raw(tmp_path, "缓存一致性协议.md", DEMO_RAW)
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05")

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise InternalError("cache write failed", code="write_failed")

    monkeypatch.setattr(compiler, "write_graph_metrics", fail)
    report = run_ingest(
        workspace=tmp_path, config=Config(mock=True), raw_file=DEMO_RAW_PATH
    )
    assert report.status == "written"
    assert report.cache_status == "stale"
    assert (tmp_path / "wiki" / "缓存一致性协议.md").is_file()


# ---------------------------------------------------------------------------
# MOC append helpers (section 7.4)
# ---------------------------------------------------------------------------


def test_moc_entry_text_uses_first_sentence_clipped() -> None:
    assert _moc_entry("p", "第一句。第二句。", "标题") == "- [[p]] — 第一句"
    long = "字" * 60
    entry = _moc_entry("p", long + "。", "标题")
    assert entry.startswith("- [[p]] — ")
    assert entry.endswith("…")
    assert len(entry.split(" — ", 1)[1]) == 40
    assert _moc_entry("p", "", "标题") == "- [[p]] — 标题"


def test_insert_moc_entry_uses_section_then_eof() -> None:
    body = "正文\n\n## 相关页面\n- [[a]] — A\n\n## 其他\n尾"
    updated = _insert_moc_entry(body, "- [[b]] — B")
    assert updated == ("正文\n\n## 相关页面\n- [[a]] — A\n- [[b]] — B\n\n## 其他\n尾\n")
    appended = _insert_moc_entry("正文", "- [[b]] — B")
    assert appended == "正文\n\n## 相关页面\n- [[b]] — B\n"


# ---------------------------------------------------------------------------
# CLI contract (section 8.2)
# ---------------------------------------------------------------------------


def test_cli_ingest_new_then_unchanged(tmp_path: Path) -> None:
    seed_pages(tmp_path)
    write_raw(tmp_path, "缓存一致性协议.md", DEMO_RAW)
    env = {"WIKIMEM_NOW": "2026-12-05"}

    first = run_cli(
        "ingest", DEMO_RAW_PATH, "--mock", "--json", cwd=tmp_path, env_extra=env
    )
    assert first.returncode == 0, first.stderr
    assert first.stderr == ""
    payload = json.loads(first.stdout)
    assert list(payload) == REPORT_KEYS
    assert payload["status"] == "written"
    assert payload["created"] == ["缓存一致性协议"]
    assert payload["cache_status"] == "fresh"
    assert payload["llm_calls"] == 0

    second = run_cli(
        "ingest", DEMO_RAW_PATH, "--mock", "--json", cwd=tmp_path, env_extra=env
    )
    assert second.returncode == 0, second.stderr
    repeat = json.loads(second.stdout)
    assert repeat["status"] == "unchanged"
    assert repeat["created"] == repeat["updated"] == repeat["pending"] == []
    assert repeat["wiki_state_after"] == payload["wiki_state_after"]
    assert repeat["llm_calls"] == 0

    human = run_cli("ingest", DEMO_RAW_PATH, "--mock", cwd=tmp_path, env_extra=env)
    assert human.returncode == 0
    assert human.stdout.startswith("WikiMem ingest · status=unchanged")
    assert human.stderr == ""


def test_cli_ingest_bad_input_uses_error_envelope(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    result = run_cli("ingest", "raw/missing.md", "--mock", "--json", cwd=tmp_path)
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["command"] == "ingest"
    assert payload["error"]["code"] == "raw_not_found"
    assert not (tmp_path / "wiki").exists()


@pytest.mark.parametrize(
    "flag", ["--top-n=5", "--strict", "--semantic", "--periphery", "--no-trace"]
)
def test_cli_ingest_rejects_foreign_flags(tmp_path: Path, flag: str) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.md").write_text("# A\n", encoding="utf-8")
    result = run_cli("ingest", "raw/a.md", "--mock", flag, cwd=tmp_path)
    assert result.returncode == 2


# ---------------------------------------------------------------------------
# demo acceptance: the 8th raw (section 9.6)
# ---------------------------------------------------------------------------


def test_demo_eighth_raw_ingest_end_to_end(tmp_path: Path) -> None:
    env = os.environ.copy()
    for name in ("WIKIMEM_MOCK", "OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME"):
        env.pop(name, None)
    env["PYTHONHASHSEED"] = "0"
    env["WIKIMEM_NOW"] = "2026-12-05"

    seeded = subprocess.run(
        [sys.executable, str(GENERATOR), "--workspace", str(tmp_path)],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert seeded.returncode == 0, seeded.stderr

    indexed = subprocess.run(
        [sys.executable, "-m", "wikimem", "index", "--mock", "--json"],
        cwd=str(tmp_path),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert indexed.returncode == 0, indexed.stderr

    first = subprocess.run(
        [
            sys.executable,
            "-m",
            "wikimem",
            "ingest",
            DEMO_RAW_PATH,
            "--mock",
            "--json",
        ],
        cwd=str(tmp_path),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert first.returncode == 0, first.stderr
    payload = json.loads(first.stdout)
    assert payload["status"] == "written"
    assert payload["created"] == ["缓存一致性协议"]
    assert payload["updated"] == []
    assert payload["pending"] == []
    assert payload["raw_sha256"] == DEMO_RAW_SHA
    assert payload["cache_status"] == "fresh"
    assert payload["llm_calls"] == 0
    assert 0 <= len(payload["moc_updated"]) <= 2

    page_path = tmp_path / "wiki" / "缓存一致性协议.md"
    assert page_path.stem == "缓存一致性协议"
    mapping, body = _split_page_text(page_path.read_text(encoding="utf-8"))
    assert list(mapping) == [
        "id",
        "title",
        "summary",
        "sources",
        "updated_at",
        "generator",
    ]
    assert mapping["id"] == "缓存一致性协议"
    assert mapping["generator"] == "mock-v1"
    assert mapping["sources"] == [{"path": DEMO_RAW_PATH, "sha256": DEMO_RAW_SHA}]
    assert body.startswith("# 缓存一致性协议")
    assert "## 要点" in body
    assert "## 溯源" in body

    for moc_id in payload["moc_updated"]:
        moc_text = (tmp_path / "wiki" / f"{moc_id}.md").read_text(encoding="utf-8")
        assert "- [[缓存一致性协议]] — " in moc_text

    metrics = json.loads(
        (tmp_path / ".wikimem" / "graph_metrics.json").read_text(encoding="utf-8")
    )
    assert len(metrics["pagerank"]) == 21
    assert "缓存一致性协议" in metrics["pagerank"]

    before_second = snapshot(tmp_path)
    second = subprocess.run(
        [
            sys.executable,
            "-m",
            "wikimem",
            "ingest",
            DEMO_RAW_PATH,
            "--mock",
            "--json",
        ],
        cwd=str(tmp_path),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    repeat = json.loads(second.stdout)
    assert repeat["status"] == "unchanged"
    assert repeat["created"] == repeat["updated"] == repeat["pending"] == []
    assert repeat["unchanged"] == ["缓存一致性协议"]
    assert repeat["llm_calls"] == 0
    assert repeat["cache_status"] == "fresh"
    assert repeat["wiki_state_after"] == payload["wiki_state_after"]
    assert snapshot(tmp_path) == before_second


# ---------------------------------------------------------------------------
# real-mode extraction (section 7.4, LLM adapter)
# ---------------------------------------------------------------------------


class FakeIngestAdapter:
    def __init__(self, response: str, dim: int = 4) -> None:
        self.response = response
        self.dim = dim
        self.chat_calls: list[list[dict[str, str]]] = []
        self.embed_calls: list[list[str]] = []

    def chat(self, messages, *, prefix_tokens_est=None) -> ChatResult:
        self.chat_calls.append([dict(message) for message in messages])
        return ChatResult(self.response, PromptCacheMetadata(mode="auto"))

    def embed(self, texts: list[str]) -> np.ndarray:
        self.embed_calls.append(list(texts))
        matrix = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, _text in enumerate(texts):
            matrix[row, 0] = 1.0
        return matrix


def real_ingest_config(tmp_path: Path, dim: int = 4) -> Config:
    config = load_config(tmp_path, mock=False, env={})
    return replace(
        config,
        embedding=replace(config.embedding, model="fake-embed", dim=dim),
    )


def test_real_ingest_uses_adapter_extraction_and_llm_v1_generator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setenv("WIKIMEM_NOW", "2026-12-05")
    write_raw(tmp_path, "缓存一致性协议.md", DEMO_RAW)
    response = json.dumps(
        {
            "title": "缓存一致性协议",
            "summary": "模型抽取的摘要。",
            "points": ["模型要点一", "模型要点二"],
        },
        ensure_ascii=False,
    )
    adapter = FakeIngestAdapter(response)
    config = real_ingest_config(tmp_path)

    first = run_ingest(
        workspace=tmp_path,
        config=config,
        raw_file=DEMO_RAW_PATH,
        adapter=adapter,
    )

    assert first.status == "written"
    assert first.created == ["缓存一致性协议"]
    assert first.llm_calls == 1
    assert first.cache_status == "fresh"
    assert len(adapter.chat_calls) == 1
    assert adapter.chat_calls[0][0]["role"] == "system"
    mapping, body = _split_page_text(
        (tmp_path / "wiki" / "缓存一致性协议.md").read_text(encoding="utf-8")
    )
    assert mapping["generator"] == "llm-v1"
    assert mapping["title"] == "缓存一致性协议"
    assert mapping["summary"] == "模型抽取的摘要。"
    assert "模型要点一" in body and "模型要点二" in body

    second = run_ingest(
        workspace=tmp_path,
        config=config,
        raw_file=DEMO_RAW_PATH,
        adapter=adapter,
    )
    assert second.status == "unchanged"
    assert second.llm_calls == 0
    assert len(adapter.chat_calls) == 1


def test_real_ingest_invalid_extraction_is_llm_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    write_raw(tmp_path, "缓存一致性协议.md", DEMO_RAW)
    adapter = FakeIngestAdapter("not json at all")

    with pytest.raises(LLMError) as error:
        run_ingest(
            workspace=tmp_path,
            config=real_ingest_config(tmp_path),
            raw_file=DEMO_RAW_PATH,
            adapter=adapter,
        )
    assert error.value.exit_code == 4
    assert not (tmp_path / "wiki" / "缓存一致性协议.md").exists()


def test_real_ingest_missing_credentials_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    write_raw(tmp_path, "缓存一致性协议.md", DEMO_RAW)

    with pytest.raises(MissingCredentialError) as error:
        run_ingest(
            workspace=tmp_path,
            config=real_ingest_config(tmp_path),
            raw_file=DEMO_RAW_PATH,
        )
    assert error.value.exit_code == 2
