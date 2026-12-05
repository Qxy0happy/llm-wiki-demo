from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from wikimem.compiler import run_index, run_lint, validate_semantic_findings
from wikimem.config import load_config
from wikimem.errors import MissingCredentialError
from wikimem.models import LintFinding, Page, SourceRef

SEVERITY = {"fatal": 0, "error": 1, "warning": 2, "info": 3}


def n1(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def write_page(
    workspace: Path,
    name: str,
    *,
    page_id: str | None = None,
    title: str | None = "Title",
    summary: str | None = "Summary",
    body: str = "",
    sources: list[dict] | None = None,
    updated_at: str | None = None,
    frontmatter: bool = True,
) -> Path:
    lines: list[str] = []
    if frontmatter:
        lines.append("---")
        if page_id is not None:
            lines.append(f"id: {page_id}")
        if title is not None:
            lines.append(f"title: {title}")
        if summary is not None:
            lines.append(f"summary: {summary}")
        if updated_at is not None:
            lines.append(f"updated_at: {updated_at}")
        if sources is not None:
            if not sources:
                lines.append("sources: []")
            else:
                lines.append("sources:")
                for source in sources:
                    lines.append(f"  - path: {source['path']}")
                    lines.append(f"    sha256: {source['sha256']}")
                    if source.get("lines") is not None:
                        lines.append(f"    lines: {source['lines']}")
        lines.append("---")
    if body:
        lines.append(body)
    text = "\n".join(lines)
    if text and not text.endswith("\n"):
        text += "\n"
    wiki = workspace / "wiki"
    wiki.mkdir(parents=True, exist_ok=True)
    path = wiki / name
    path.write_text(text, encoding="utf-8")
    return path


def make_source(
    workspace: Path,
    name: str,
    text: str = "Raw source text.\n",
    *,
    lines: str | None = None,
) -> dict:
    raw = workspace / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / name).write_text(text, encoding="utf-8")
    digest = hashlib.sha256(n1(text).encode("utf-8")).hexdigest()
    return {"path": f"raw/{name}", "sha256": digest, "lines": lines}


def make_config(workspace: Path, mock: bool = True):
    return load_config(workspace, mock=mock)


def sort_key(finding: LintFinding):
    severity = SEVERITY[finding.severity]
    if finding.page_id is None:
        return (severity, 0, finding.code)
    return (
        severity,
        1,
        -(finding.pagerank if finding.pagerank is not None else 0.0),
        finding.page_id,
        finding.file or "",
        finding.line or 0,
        finding.code,
    )


def assert_sorted(findings: list[LintFinding]) -> None:
    keys = [sort_key(finding) for finding in findings]
    assert keys == sorted(keys)


def codes(report) -> list[str]:
    return [finding.code for finding in report.findings]


def fixture_workspace(tmp_path: Path) -> Path:
    (tmp_path / "wiki").mkdir(parents=True, exist_ok=True)
    source = make_source(tmp_path, "alpha.txt", "Alpha raw.\n")
    write_page(
        tmp_path,
        "alpha.md",
        page_id="alpha",
        title="Alpha",
        summary="Alpha summary",
        body="[[beta]]",
        sources=[source],
    )
    write_page(
        tmp_path,
        "beta.md",
        page_id="beta",
        title="Beta",
        summary="Beta summary",
        body="[[alpha]] [[ghost]]",
        sources=[source],
    )
    write_page(
        tmp_path,
        "nosrc.md",
        page_id="nosrc",
        title="No source",
        summary="No source summary",
    )
    write_page(
        tmp_path,
        "orphan.md",
        page_id="orphan",
        title="Orphan",
        summary="Orphan summary",
        sources=[source],
    )
    return tmp_path


def test_lint_fixture_severities_order_and_summary(tmp_path: Path) -> None:
    workspace = fixture_workspace(tmp_path)
    report = run_lint(workspace=workspace, config=make_config(workspace), top_n=20)

    assert report.command == "lint"
    assert report.params == {
        "top_n": 20,
        "strict": False,
        "periphery": False,
        "semantic": False,
    }
    assert report.summary == {"fatal": 0, "error": 1, "warning": 3, "info": 0}
    assert report.suppressed == {}
    assert codes(report) == [
        "missing_sources",
        "dead_link",
        "orphan",
        "orphan",
    ]
    assert report.findings[0].severity == "error"
    assert [finding.severity for finding in report.findings] == sorted(
        (finding.severity for finding in report.findings),
        key=lambda severity: SEVERITY[severity],
    )
    assert report.findings[0].code == "missing_sources"
    assert report.findings[0].page_id == "nosrc"
    assert_sorted(report.findings)

    dead = [finding for finding in report.findings if finding.code == "dead_link"]
    assert len(dead) == 1
    assert dead[0].page_id == "beta"
    assert dead[0].file == "wiki/beta.md"
    assert dead[0].details == {"target": "ghost"}
    assert isinstance(dead[0].pagerank, float)
    assert isinstance(dead[0].rank, int)

    assert report.graph["graph_available"] is True
    assert report.graph["nodes"] == 4
    assert report.graph["pagerank_alpha"] == 0.15
    assert report.graph["pagerank_converged"] is True
    assert report.wiki_state_hash


def test_lint_duplicate_id_is_fatal_and_disables_graph(tmp_path: Path) -> None:
    (tmp_path / "wiki").mkdir()
    source = make_source(tmp_path, "alpha.txt")
    write_page(
        tmp_path,
        "one.md",
        page_id="dup",
        title="One",
        summary="One summary",
        sources=[source],
    )
    write_page(
        tmp_path,
        "two.md",
        page_id="dup",
        title="Two",
        summary="Two summary",
        sources=[source],
    )

    report = run_lint(workspace=tmp_path, config=make_config(tmp_path), top_n=20)

    assert report.summary == {"fatal": 1, "error": 0, "warning": 0, "info": 0}
    assert report.graph["graph_available"] is False
    assert report.graph["pagerank_converged"] is False
    assert report.graph["nodes"] == 0
    assert report.graph["edges"] == 0
    assert codes(report) == ["duplicate_id"]
    finding = report.findings[0]
    assert finding.severity == "fatal"
    assert finding.page_id == "dup"
    assert finding.details["files"] == ["wiki/one.md", "wiki/two.md"]


def test_lint_graph_unavailable_only_for_duplicate_id(tmp_path: Path) -> None:
    clean = fixture_workspace(tmp_path / "clean")
    assert (
        run_lint(workspace=clean, config=make_config(clean), top_n=20).graph[
            "graph_available"
        ]
        is True
    )

    duplicate = tmp_path / "duplicate"
    (duplicate / "wiki").mkdir(parents=True)
    write_page(duplicate, "a.md", page_id="dup", sources=[])
    write_page(duplicate, "b.md", page_id="dup", sources=[])
    report = run_lint(workspace=duplicate, config=make_config(duplicate), top_n=20)
    assert report.graph["graph_available"] is False


def test_lint_top_n_truncates_only_warning_and_info(tmp_path: Path) -> None:
    (tmp_path / "wiki").mkdir()
    source = make_source(tmp_path, "alpha.txt")
    write_page(
        tmp_path,
        "p1.md",
        page_id="p1",
        body="[[p2]] [[ghost1]]",
        sources=[source],
    )
    write_page(
        tmp_path,
        "p2.md",
        page_id="p2",
        body="[[p1]] [[ghost2]]",
        sources=[source],
    )
    write_page(
        tmp_path,
        "p3.md",
        page_id="p3",
        body="[[p1]] [[ghost3]]",
        sources=[source],
    )
    write_page(tmp_path, "nosrc.md", page_id="nosrc")

    full = run_lint(workspace=tmp_path, config=make_config(tmp_path), top_n=0)
    assert full.summary["error"] == 1
    assert full.summary["warning"] == 4
    assert len(full.findings) == 5

    limited = run_lint(workspace=tmp_path, config=make_config(tmp_path), top_n=1)
    assert limited.summary == full.summary
    assert [f.severity for f in limited.findings].count("error") == 1
    displayed_warnings = [
        f for f in limited.findings if f.severity in ("warning", "info")
    ]
    assert len(displayed_warnings) == 1
    assert sum(limited.suppressed.values()) == 3
    assert limited.suppressed
    assert list(limited.suppressed) == sorted(limited.suppressed)


def test_lint_is_read_only(tmp_path: Path) -> None:
    workspace = fixture_workspace(tmp_path)

    def snapshot() -> dict[str, str]:
        hashes: dict[str, str] = {}
        for path in sorted(workspace.rglob("*")):
            if path.is_file():
                hashes[str(path.relative_to(workspace))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
        return hashes

    before = snapshot()
    run_lint(workspace=workspace, config=make_config(workspace), top_n=20)
    assert snapshot() == before
    assert not (workspace / ".wikimem").exists()

    run_index(workspace=workspace, config=make_config(workspace), top_n=5)
    before_indexed = snapshot()
    report = run_lint(workspace=workspace, config=make_config(workspace), top_n=20)
    assert snapshot() == before_indexed
    assert report.graph["graph_available"] is True
    assert not (workspace / ".wikimem" / "traces").exists()


def test_lint_periphery_info_only_with_flag(tmp_path: Path) -> None:
    (tmp_path / "wiki").mkdir()
    source = make_source(tmp_path, "alpha.txt")
    write_page(tmp_path, "a.md", page_id="a", body="[[b]]", sources=[source])
    write_page(tmp_path, "b.md", page_id="b", body="[[a]] [[c]]", sources=[source])
    write_page(tmp_path, "c.md", page_id="c", body="[[b]]", sources=[source])
    config = make_config(tmp_path)

    plain = run_lint(workspace=tmp_path, config=config, top_n=20)
    assert "peripheral_page" not in codes(plain)
    assert plain.summary["info"] == 0

    peripheral = run_lint(workspace=tmp_path, config=config, top_n=20, periphery=True)
    pages = sorted(
        str(f.page_id) for f in peripheral.findings if f.code == "peripheral_page"
    )
    assert pages == ["a", "c"]
    assert all(
        f.severity == "info" and f.details == {"degree": 1}
        for f in peripheral.findings
        if f.code == "peripheral_page"
    )
    assert peripheral.params["periphery"] is True


def test_lint_checks_frontmatter_sources_and_updated_at(tmp_path: Path) -> None:
    (tmp_path / "wiki").mkdir()
    good = make_source(tmp_path, "good.txt", "Good raw.\n")
    write_page(
        tmp_path,
        "outside.md",
        page_id="outside",
        sources=[{"path": "../secret.txt", "sha256": "0" * 64, "lines": None}],
    )
    write_page(
        tmp_path,
        "missing.md",
        page_id="missing",
        sources=[{"path": "raw/nope.txt", "sha256": "0" * 64, "lines": None}],
    )
    write_page(
        tmp_path,
        "anchor.md",
        page_id="anchor",
        sources=[dict(good, lines="1-2")],
    )
    write_page(
        tmp_path,
        "range.md",
        page_id="range",
        sources=[dict(good, lines="L9-L20")],
    )
    write_page(
        tmp_path,
        "hash.md",
        page_id="hash",
        sources=[dict(good, sha256="0" * 64)],
    )
    write_page(
        tmp_path,
        "summary.md",
        page_id="summary",
        summary="x" * 121,
        sources=[good],
    )
    write_page(
        tmp_path,
        "notime.md",
        page_id="notime",
        updated_at="yesterday",
        sources=[good],
    )
    write_page(
        tmp_path,
        "nofm.md",
        page_id=None,
        title=None,
        summary=None,
        body="plain body",
        frontmatter=False,
    )

    report = run_lint(workspace=tmp_path, config=make_config(tmp_path), top_n=0)
    found = set(codes(report))
    assert {
        "source_outside_raw",
        "dangling_source",
        "invalid_source_anchor",
        "source_range_invalid",
        "source_hash_mismatch",
        "invalid_summary",
        "updated_at_invalid",
        "missing_frontmatter",
        "missing_sources",
        "missing_title",
        "missing_summary",
    } <= found
    assert report.summary["fatal"] == 0


def test_semantic_validation_accepts_only_verbatim_claims(tmp_path: Path) -> None:
    (tmp_path / "wiki").mkdir()
    source = make_source(tmp_path, "alpha.txt", "The cache is fast.\n")
    page = Page(
        id="alpha",
        title="Alpha",
        summary="Summary",
        body="The cache is fast. It is small.",
        sources=[SourceRef(**source)],
        path="wiki/alpha.md",
    )
    page_source_texts = {"raw/alpha.txt": "The cache is fast.\n"}
    raw = [
        {
            "code": "semantic_drift",
            "claim": "The cache is fast.",
            "source_path": "raw/alpha.txt",
            "lines": "L1",
            "quote": "The cache is fast.",
            "rationale": "matches",
        },
        {
            "code": "semantic_drift",
            "claim": "The cache is fast.",
            "source_path": "raw/alpha.txt",
            "lines": "L1",
            "quote": "not present",
        },
        {
            "code": "made_up",
            "claim": "The cache is fast.",
            "source_path": "raw/alpha.txt",
            "quote": "The cache is fast.",
        },
        {
            "code": "semantic_drift",
            "claim": "not in page",
            "source_path": "raw/alpha.txt",
            "quote": "The cache is fast.",
        },
        {
            "code": "semantic_drift",
            "claim": "The cache is fast.",
            "source_path": "raw/other.txt",
            "quote": "The cache is fast.",
        },
        "not a mapping",
    ]

    accepted, dropped = validate_semantic_findings(page, raw, page_source_texts)
    assert dropped == 5
    assert len(accepted) == 1
    finding = accepted[0]
    assert finding.code == "semantic_drift"
    assert finding.severity == "warning"
    assert finding.page_id == "alpha"
    assert finding.details["quote"] == "The cache is fast."
    assert finding.details["lines"] == "L1"


def test_lint_semantic_uses_injected_auditor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "wiki").mkdir()
    source = make_source(tmp_path, "alpha.txt", "The cache is fast.\n")
    write_page(
        tmp_path,
        "alpha.md",
        page_id="alpha",
        body="The cache is fast.",
        sources=[source],
    )
    monkeypatch.delenv("WIKIMEM_MOCK", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    config = make_config(tmp_path, mock=False)
    calls: list[str] = []

    def auditor(page: Page, contexts: list[dict]) -> list[dict]:
        calls.append(page.id)
        assert contexts[0]["path"] == "raw/alpha.txt"
        return [
            {
                "code": "semantic_drift",
                "claim": "The cache is fast.",
                "source_path": "raw/alpha.txt",
                "lines": "L1",
                "quote": "The cache is fast.",
                "rationale": "supported",
            }
        ]

    report = run_lint(
        workspace=tmp_path,
        config=config,
        top_n=20,
        semantic=True,
        auditor=auditor,
    )
    assert calls == ["alpha"]
    assert report.params["semantic"] == "enabled"
    semantic = [f for f in report.findings if f.code == "semantic_drift"]
    assert len(semantic) == 1
    assert semantic[0].page_id == "alpha"
    assert isinstance(semantic[0].pagerank, float)
    assert report.summary["warning"] >= 1


def test_lint_semantic_mock_skips_without_calling_auditor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = fixture_workspace(tmp_path)
    monkeypatch.delenv("WIKIMEM_MOCK", raising=False)

    def auditor(page: Page, contexts: list[dict]) -> list[dict]:
        raise AssertionError("mock mode must not call the semantic auditor")

    report = run_lint(
        workspace=workspace,
        config=make_config(workspace, mock=True),
        top_n=20,
        semantic=True,
        auditor=auditor,
    )
    assert report.params["semantic"] == "skipped_mock"


def test_lint_semantic_requires_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = fixture_workspace(tmp_path)
    monkeypatch.delenv("WIKIMEM_MOCK", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)

    with pytest.raises(MissingCredentialError) as error:
        run_lint(
            workspace=workspace,
            config=make_config(workspace, mock=False),
            top_n=20,
            semantic=True,
        )
    assert error.value.exit_code == 2


def test_lint_semantic_duplicate_skips_no_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "wiki").mkdir()
    write_page(tmp_path, "a.md", page_id="dup", sources=[])
    write_page(tmp_path, "b.md", page_id="dup", sources=[])
    monkeypatch.delenv("WIKIMEM_MOCK", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_NAME", "test-model")

    report = run_lint(
        workspace=tmp_path,
        config=make_config(tmp_path, mock=False),
        top_n=20,
        semantic=True,
    )
    assert report.params["semantic"] == "skipped_no_graph"
    assert report.graph["graph_available"] is False


def test_lint_semantic_mock_duplicate_reports_no_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "wiki").mkdir()
    write_page(tmp_path, "a.md", page_id="dup", sources=[])
    write_page(tmp_path, "b.md", page_id="dup", sources=[])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)

    report = run_lint(
        workspace=tmp_path,
        config=make_config(tmp_path, mock=True),
        top_n=20,
        semantic=True,
    )
    assert report.params["semantic"] == "skipped_no_graph"
    assert report.graph["graph_available"] is False


def test_lint_semantic_real_uses_injected_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = fixture_workspace(tmp_path)
    monkeypatch.delenv("WIKIMEM_MOCK", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_NAME", "test-model")

    class FakeAdapter:
        def chat(self, messages, *, prefix_tokens_est=None):
            from wikimem.llm import ChatResult, PromptCacheMetadata

            return ChatResult("[]", PromptCacheMetadata())

    report = run_lint(
        workspace=workspace,
        config=make_config(workspace, mock=False),
        top_n=20,
        semantic=True,
        adapter=FakeAdapter(),
    )
    assert report.params["semantic"] == "enabled"


def test_lint_semantic_page_failure_is_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "wiki").mkdir()
    write_page(tmp_path, "alpha.md", page_id="alpha", sources=[])
    monkeypatch.delenv("WIKIMEM_MOCK", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_NAME", "test-model")

    def auditor(page: Page, contexts: list[dict]) -> list[dict]:
        raise ValueError("boom")

    report = run_lint(
        workspace=tmp_path,
        config=make_config(tmp_path, mock=False),
        top_n=20,
        semantic=True,
        auditor=auditor,
    )
    failed = [f for f in report.findings if f.code == "semantic_audit_failed"]
    assert len(failed) == 1
    assert failed[0].severity == "warning"
    assert failed[0].details == {"error": "boom"}


def test_lint_strict_does_not_change_report_semantics(tmp_path: Path) -> None:
    workspace = fixture_workspace(tmp_path)
    report = run_lint(
        workspace=workspace,
        config=make_config(workspace),
        top_n=20,
        strict=True,
    )
    assert report.params["strict"] is True
    assert report.summary["error"] == 1


def test_lint_combined_fixture_orders_fatal_error_warning(tmp_path: Path) -> None:
    (tmp_path / "wiki").mkdir()
    source = make_source(tmp_path, "alpha.txt")
    write_page(
        tmp_path,
        "dup-one.md",
        page_id="dup",
        title="Dup one",
        summary="Dup one summary",
        sources=[source],
    )
    write_page(
        tmp_path,
        "dup-two.md",
        page_id="dup",
        title="Dup two",
        summary="Dup two summary",
        sources=[source],
    )
    write_page(tmp_path, "nosrc.md", page_id="nosrc")
    write_page(
        tmp_path,
        "dead.md",
        page_id="dead",
        title="Dead",
        summary="Dead summary",
        body="[[ghost]]",
        sources=[source],
    )

    report = run_lint(workspace=tmp_path, config=make_config(tmp_path), top_n=0)

    assert report.summary == {"fatal": 1, "error": 1, "warning": 1, "info": 0}
    assert codes(report) == ["duplicate_id", "missing_sources", "dead_link"]
    assert report.graph["graph_available"] is False
    assert report.findings[0].severity == "fatal"
    assert report.findings[1].severity == "error"
    assert report.findings[2].severity == "warning"
    assert_sorted(report.findings)
