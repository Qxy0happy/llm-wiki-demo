from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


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


def parse_single_json_document(stdout: str) -> dict:
    decoder = json.JSONDecoder()
    payload, end = decoder.raw_decode(stdout.lstrip())
    assert stdout.lstrip()[end:].strip() == ""
    assert isinstance(payload, dict)
    return payload


def n1(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def sha(text: str) -> str:
    return hashlib.sha256(n1(text).encode("utf-8")).hexdigest()


def write_raw(workspace: Path, name: str, text: str) -> dict:
    raw = workspace / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / name).write_text(text, encoding="utf-8")
    return {"path": f"raw/{name}", "sha256": sha(text), "lines": None}


def write_page(
    workspace: Path,
    name: str,
    *,
    page_id: str,
    title: str = "Title",
    summary: str = "Summary",
    body: str = "",
    sources: list[dict] | None = None,
) -> None:
    lines = [
        "---",
        f"id: {page_id}",
        f"title: {title}",
        f"summary: {summary}",
    ]
    if sources is not None:
        if not sources:
            lines.append("sources: []")
        else:
            lines.append("sources:")
            for source in sources:
                lines.append(f"  - path: {source['path']}")
                lines.append(f"    sha256: {source['sha256']}")
    lines.append("---")
    if body:
        lines.append(body)
    text = "\n".join(lines) + "\n"
    wiki = workspace / "wiki"
    wiki.mkdir(parents=True, exist_ok=True)
    (wiki / name).write_text(text, encoding="utf-8")


def warning_workspace(tmp_path: Path) -> Path:
    (tmp_path / "wiki").mkdir()
    source = write_raw(tmp_path, "alpha.txt", "Alpha raw.\n")
    write_page(
        tmp_path,
        "alpha.md",
        page_id="alpha",
        body="[[beta]]",
        sources=[source],
    )
    write_page(
        tmp_path,
        "beta.md",
        page_id="beta",
        body="[[alpha]] [[ghost]]",
        sources=[source],
    )
    return tmp_path


def duplicate_workspace(tmp_path: Path) -> Path:
    (tmp_path / "wiki").mkdir()
    source = write_raw(tmp_path, "alpha.txt", "Alpha raw.\n")
    write_page(tmp_path, "one.md", page_id="dup", sources=[source])
    write_page(tmp_path, "two.md", page_id="dup", sources=[source])
    return tmp_path


def tree_hashes(workspace: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(workspace.rglob("*")):
        if path.is_file():
            result[str(path.relative_to(workspace))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return result


def test_lint_json_shape_and_exit_zero(tmp_path: Path) -> None:
    workspace = warning_workspace(tmp_path)
    result = run_cli("lint", "--mock", "--json", cwd=workspace)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    payload = parse_single_json_document(result.stdout)
    assert list(payload) == [
        "schema_version",
        "command",
        "workspace",
        "wiki_state_hash",
        "graph",
        "params",
        "summary",
        "suppressed",
        "findings",
    ]
    assert payload["schema_version"] == 1
    assert payload["command"] == "lint"
    assert payload["workspace"] == str(workspace.resolve())
    assert list(payload["graph"]) == [
        "nodes",
        "edges",
        "graph_available",
        "pagerank_alpha",
        "pagerank_converged",
        "pagerank_iterations",
    ]
    assert payload["graph"]["graph_available"] is True
    assert payload["graph"]["pagerank_alpha"] == 0.15
    assert payload["params"] == {
        "top_n": 20,
        "strict": False,
        "periphery": False,
        "semantic": False,
    }
    assert list(payload["summary"]) == ["fatal", "error", "warning", "info"]
    assert payload["summary"] == {"fatal": 0, "error": 0, "warning": 1, "info": 0}
    assert payload["suppressed"] == {}
    assert [finding["code"] for finding in payload["findings"]] == ["dead_link"]
    finding = payload["findings"][0]
    assert list(finding) == [
        "code",
        "severity",
        "message",
        "page_id",
        "file",
        "line",
        "pagerank",
        "rank",
        "details",
    ]
    assert finding["severity"] == "warning"
    assert finding["page_id"] == "beta"
    assert finding["details"] == {"target": "ghost"}
    assert isinstance(finding["pagerank"], float)
    assert finding["rank"] == 2
    assert len(payload["wiki_state_hash"]) == 64


def test_lint_strict_warning_only_exits_one(tmp_path: Path) -> None:
    workspace = warning_workspace(tmp_path)
    plain = run_cli("lint", "--mock", "--json", cwd=workspace)
    strict = run_cli("lint", "--mock", "--json", "--strict", cwd=workspace)

    assert plain.returncode == 0
    assert strict.returncode == 1
    payload = parse_single_json_document(strict.stdout)
    assert payload["params"]["strict"] is True
    assert payload["summary"]["error"] == 0
    assert payload["summary"]["fatal"] == 0
    assert payload["summary"]["warning"] == 1


def test_lint_duplicate_id_exits_three(tmp_path: Path) -> None:
    workspace = duplicate_workspace(tmp_path)
    result = run_cli("lint", "--mock", "--json", cwd=workspace)

    assert result.returncode == 3
    payload = parse_single_json_document(result.stdout)
    assert payload["summary"]["fatal"] == 1
    assert payload["graph"]["graph_available"] is False
    assert payload["graph"]["pagerank_converged"] is False
    assert payload["findings"][0]["code"] == "duplicate_id"
    assert payload["findings"][0]["severity"] == "fatal"


def test_lint_empty_wiki_is_clean(tmp_path: Path) -> None:
    (tmp_path / "wiki").mkdir()
    result = run_cli("lint", "--mock", "--json", cwd=tmp_path)

    assert result.returncode == 0
    payload = parse_single_json_document(result.stdout)
    assert payload["summary"] == {"fatal": 0, "error": 0, "warning": 0, "info": 0}
    assert payload["findings"] == []
    assert payload["graph"] == {
        "nodes": 0,
        "edges": 0,
        "graph_available": True,
        "pagerank_alpha": 0.15,
        "pagerank_converged": True,
        "pagerank_iterations": 0,
    }


def test_lint_human_output_is_stable(tmp_path: Path) -> None:
    workspace = warning_workspace(tmp_path)
    first = run_cli("lint", "--mock", cwd=workspace)
    second = run_cli("lint", "--mock", cwd=workspace)

    assert first.returncode == 0
    assert first.stdout == second.stdout
    assert first.stdout.startswith("WikiMem lint · fatal=0 error=0 warning=1 info=0")
    assert "WARNING dead_link" in first.stdout
    assert "findings: 1" in first.stdout
    assert first.stderr == ""
    assert "2026" not in first.stdout


def test_lint_semantic_mock_reports_skipped(tmp_path: Path) -> None:
    workspace = warning_workspace(tmp_path)
    result = run_cli("lint", "--mock", "--semantic", "--json", cwd=workspace)

    assert result.returncode == 0
    payload = parse_single_json_document(result.stdout)
    assert payload["params"]["semantic"] == "skipped_mock"


def test_lint_top_n_and_suppressed_in_json(tmp_path: Path) -> None:
    workspace = warning_workspace(tmp_path)
    source = {"path": "raw/alpha.txt", "sha256": sha("Alpha raw.\n"), "lines": None}
    for index in ("one", "two", "three"):
        write_page(
            workspace,
            f"{index}.md",
            page_id=index,
            body="[[alpha]] [[ghost]]",
            sources=[source],
        )

    result = run_cli("lint", "--mock", "--json", "--top-n", "1", cwd=workspace)

    assert result.returncode == 0
    payload = parse_single_json_document(result.stdout)
    assert payload["params"]["top_n"] == 1
    assert payload["summary"]["warning"] == 4
    warnings = [
        finding for finding in payload["findings"] if finding["severity"] == "warning"
    ]
    assert len(warnings) == 1
    assert sum(payload["suppressed"].values()) == 3
    assert list(payload["suppressed"]) == sorted(payload["suppressed"])


def test_lint_cli_is_read_only(tmp_path: Path) -> None:
    workspace = warning_workspace(tmp_path)
    before = tree_hashes(workspace)
    result = run_cli("lint", "--mock", "--json", cwd=workspace)
    assert result.returncode == 0
    assert tree_hashes(workspace) == before
    assert not (workspace / ".wikimem").exists()
